import argparse
import torch
from src.train import train, test
from experiments.util import load_config_module, dump_to_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", help="Python config file", type=str)
    args = parser.parse_args()

    config = load_config_module(args.config)
    print(f"Loaded config for training from {args.config}")

    train_ds = (
        config.source_ds['train'].select_columns(['image', 'label'])
        .rename_column('image', 'input')
    )

    test_ds = (
        config.source_ds['test'].select_columns(['image', 'label'])
        .rename_column('image', 'input')
    )

    train_loader = torch.utils.data.DataLoader(train_ds, **config.loader_kwargs)
    test_loader = torch.utils.data.DataLoader(test_ds, **config.loader_kwargs)
    
    optimizer_cls = getattr(config, 'optimizer_cls', torch.optim.SGD)
    optimizer_kwargs = getattr(config, 'optimizer_kwargs', None)
    lr_scheduler_cls= getattr(config, 'lr_scheduler_cls', None)
    lr_scheduler_kwargs = getattr(config, 'lr_scheduler_kwargs', None)

    model = config.init_model(saved=False, freeze_weights=False)
    model, train_losses, train_errors = train(
        model, 
        train_loader, 
        config.surrogate_criterion, 
        config.exact_criterion,
        num_epochs=config.num_epochs, 
        optimizer_cls=optimizer_cls,
        lr_scheduler_cls=lr_scheduler_cls,
        optimizer_kwargs=optimizer_kwargs,
        lr_scheduler_kwargs=lr_scheduler_kwargs,
        #get_save_path=None,
        device=config.device, 
        progress_bar=True,
        #save_interval = 5
    )

    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, config.model_path)
    print(f"Saved trained model to {str(config.model_path)}")
    train_stats = {'train_losses': train_losses, 'train_errors': train_errors}
    train_stats_fname = str(config.model_path.stem) + "_stats.json"
    dump_to_json(train_stats, config.model_path.parent / train_stats_fname)
    print(f"Saved training stats to {str(config.model_path.parent / train_stats_fname)}")

    print(f"Error of model on held-out source data is {test(model, test_loader, config.exact_criterion, device=config.device)}")