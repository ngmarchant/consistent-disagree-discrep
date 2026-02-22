import argparse
import torch
from torchvision.transforms.functional import to_pil_image
import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets
from experiments.train import load_config_module
from experiments.util import ExperimentLogger
from sklearn.model_selection import train_test_split
from src.dis2 import dis2
from src.train import test
from experiments.attack import DisDisAttack
from dataclasses import asdict
import psutil
from math import floor

from typing import Sequence, Callable
from types import ModuleType


def replace_rows(indices, dataset: Dataset, replace_dataset: Dataset):
    """Replace entire rows at specified indices"""
    indices_set = set(indices)
    keep_indices = [i for i in range(len(dataset)) if not i in indices_set]
    
    keep_dataset = dataset.select(keep_indices, keep_in_memory=True)
    combined = concatenate_datasets([keep_dataset, replace_dataset])
    
    # Create proper ordering
    final_indices = keep_indices + indices
    sort_order = sorted(range(len(dataset)), key=lambda i: final_indices[i])
    
    return combined.select(sort_order, keep_in_memory=True)


def adversarial_benign_split(
    num_total: int, 
    adversarial_size: float | int, 
    generator: np.random.Generator
) -> tuple[list[int], list[int]]:
    if (isinstance(adversarial_size, float) and adversarial_size == 1.0) or \
        (adversarial_size == num_total): 
        adversarial_idx = list(range(num_total))
        benign_idx = []
    elif adversarial_size == 0: 
        adversarial_idx = []
        benign_idx = list(range(num_total))
    else:
        random_state = np.random.RandomState(generator.bit_generator)
        adversarial_idx, benign_idx = train_test_split(
            range(num_total), 
            train_size=adversarial_size, 
            random_state=random_state
        )
    return adversarial_idx, benign_idx


def attack_target_dataset(
    target_ds: DatasetDict, 
    source_ds: Dataset, 
    model: torch.nn.Module,
    attack: DisDisAttack, 
    config: ModuleType
) -> tuple[DatasetDict, dict[str, list[int]]]:
    splits = ('train_attack', 'train_eval', 'test_eval')

    # For each split, generate indices to randomly split further into adversarial/benign examples
    adv_benign_idx = {}
    for split in splits:
        adv_idx, benign_idx = adversarial_benign_split(
            len(target_ds[split]), 
            adversarial_size=config.adversarial_size[split], 
            generator=config.generator
        )
        adv_benign_idx[split] = {'adversarial': adv_idx, 'benign': benign_idx}

    
    target_ds_benign_attack = target_ds['train_attack'].select(adv_benign_idx['train_attack']['benign'])

    target_ds_adv = DatasetDict({
        split: target_ds[split].select(adv_benign_idx[split]['adversarial']) for split in splits
    })

    critic = config.init_critic(model)
    target_ds_adv = attack.run(
        target_ds_adv, 
        source_ds, 
        model, 
        critic, 
        config.attack_critic_config, 
        target_ds_benign=target_ds_benign_attack, 
        batch_size=config.attack_batch_size, 
        loader_kwargs=config.loader_kwargs, 
        progress_bar=True,
        device=config.device
    )

    return (
        DatasetDict({
            'train_eval': replace_rows(adv_benign_idx['train_eval']['adversarial'], target_ds['train_eval'], target_ds_adv['train_eval']), 
            'test_eval': replace_rows(adv_benign_idx['test_eval']['adversarial'], target_ds['test_eval'], target_ds_adv['test_eval'])
        }), 
        {
            'train_eval': adv_benign_idx['train_eval']['adversarial'], 
            'test_eval': adv_benign_idx['test_eval']['adversarial']
        }
    )


def save_selected_images(
    dataset: Dataset, 
    indices: Sequence[int],
    get_path: Callable[[str], str]
) -> None:
    for i in indices:
        image = to_pil_image(dataset[i]['input'])
        image.save(get_path(f'{i}'))
        

def evaluate_surrogates(
    source: DatasetDict,
    target: DatasetDict,
    model: torch.nn.Module, 
    config: ModuleType, 
    attack_name: str | None,
    attack_config: DisDisAttack | None,
    results_logger: ExperimentLogger
) -> None:
    source_test_loader = torch.utils.data.DataLoader(source['test_eval'], **config.loader_kwargs) # type: ignore
    source_train_loader = torch.utils.data.DataLoader(source['train_eval'], **config.loader_kwargs) # type: ignore
    target_test_loader = torch.utils.data.DataLoader(target['test_eval'], **config.loader_kwargs) # type: ignore
    target_train_loader = torch.utils.data.DataLoader(target['train_eval'], **config.loader_kwargs) # type: ignore

    for name, surrogate_criterion in config.surrogate_criteria.items():
        print(f"Estimating error bound using {name} surrogate")
        critic = config.init_critic(model)
        
        dis2_result = dis2(
            source_test_loader, 
            target_test_loader, 
            source_train_loader, 
            target_train_loader, 
            model, 
            critic, 
            config.exact_criterion, 
            surrogate_criterion, 
            config.critic_config,
            delta=config.delta
        )

        target_error = test(model, target_test_loader, config.exact_criterion, device=config.device)
        
        results = {
            'attack_name': attack_name if attack_name is not None else 'NA',
            'attack_config': attack_config,
            'surrogate_eval': name,
            'target_size': len(target['test_eval']), 
            'source_size': len(source['test_eval']),
            'target_error': target_error, 
            **asdict(dis2_result)
        }

        results_logger.log(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", help="Python config file", type=str)
    args = parser.parse_args()

    config = load_config_module(args.config)
    print(f"Loaded config for evaluation from {args.config}")

    model = config.init_model(saved=True, freeze_weights=True)

    num_proc = len(psutil.Process().cpu_affinity()) # type: ignore
    
    if hasattr(config, 'writer_batch_size'):
        writer_batch_size = config.writer_batch_size
    else:
        writer_batch_size = 1000

    source_ds = (
        config.source_ds.select_columns(['image', 'label'])
        .rename_column('image', 'input')
        .map(lambda x: x, num_proc=num_proc-1, writer_batch_size=writer_batch_size)  # Cache preprocessed images
    )

    target_ds = (
        config.target_ds.select_columns(['image', 'label'])
        .rename_column('image', 'input')
        .map(lambda x: x, num_proc=num_proc-1, writer_batch_size=writer_batch_size)  # Cache preprocessed images
    )

    # Critic training and PGD expects torch format
    source_ds.set_format('torch')
    target_ds.set_format('torch')

    with ExperimentLogger(config.eval_results_path, overwrite=True) as results_logger:
        
        if not hasattr(config, 'attacks') or config.attacks is None:
            evaluate_surrogates(
                source_ds,
                target_ds,
                model, 
                config, 
                'NA',
                None,
                results_logger
            )
            exit()

        # Indices that specify which attack examples to save (do this now so we are saving the same set of images for 
        # each sub-experiment)
        adv_to_save_idx = {}
        for split in ('test_eval', 'train_eval'):
            adversarial_size = config.adversarial_size[split]
            if isinstance(adversarial_size, float):
                adversarial_size = floor(adversarial_size * len(target_ds[split]))
            else:
                adversarial_size = min(adversarial_size, len(target_ds[split]))
            num_adversarial_to_save = min(config.num_adversarial_to_save[split], adversarial_size)
            adv_to_save_idx[split], _ = adversarial_benign_split(
                adversarial_size, 
                adversarial_size=num_adversarial_to_save, 
                generator=config.generator
            )

        # Track whether we've saved the benign versions of each attack example (only need to do it for the first 
        # sub-experiment)
        saved_benign = False

        for attack_name, attack in config.attacks.items():
            
            if attack is not None:
                print(f"Generating adversarial target data using {attack_name} surrogate")
                target_ds_adv, adv_idx = attack_target_dataset(
                    target_ds, 
                    source_ds['train_attack'], 
                    model, 
                    attack,
                    config 
                )
                
                if not saved_benign:
                    for split in ('test_eval', 'train_eval'):
                        save_selected_images(
                            target_ds[split],
                            [adv_idx[split][i] for i in adv_to_save_idx[split]],
                            lambda label: str(config.eval_save_path / f"target_{split}_benign_{label}.png")
                        )
                    saved_benign = True

                for split in ('test_eval', 'train_eval'):
                    save_selected_images(
                        target_ds_adv[split],
                        [adv_idx[split][i] for i in adv_to_save_idx[split]],
                        lambda label: str(config.eval_save_path / f"target_{split}_adversarial_{attack_name}_{label}.png")
                    )
            else:
                target_ds_adv = target_ds
            
            target_ds_adv.set_format('torch')
            
            evaluate_surrogates(
                source_ds,
                target_ds_adv,
                model, 
                config, 
                attack_name,
                attack,
                results_logger
            )

    