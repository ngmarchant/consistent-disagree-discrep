import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.types import Device
from torch.autograd.functional import jacobian
from datasets import Dataset, concatenate_datasets, DatasetDict
from torch.utils.data import DataLoader
from dataclasses import dataclass
from typing import Literal, Any
from tqdm import tqdm 

from src.dis2 import LinearCritic, train_critics, CriticTrainingConfig
from src.loss import DisDisLoss


@dataclass
class DisDisAttack:
    """Generates adversarial target data to minimize disagreement discrepancy
    
    This attack alternates between:
        1. Training a critic to maximize disagreement discrepancy on the current target data
        2. Perturbing the target data to minimize disagreement discrepancy using the trained critic
    
    The attack is designed to violate theoretical bounds based on disagreement discrepancy
    by finding adversarial perturbations that minimize the bound's tightness.
    """

    exact_criterion: nn.Module
    """Loss function for disagreement discrepancy"""

    surrogate_criterion: DisDisLoss
    """Surrogate loss functions for disagreement discrepancy"""

    epsilon: float = 16/255
    """Bound on the L-p norm of the perturbation per input"""
    
    num_steps: int = 10
    """Number of steps, where each step optimizes the critic, followed by the perturbation"""
    
    step_size: float = 8/255
    """Size of step using signed gradient"""

    norm: Literal[1, 2, 'inf'] = 'inf'
    """L-p norm type used to measure the size of the perturbation"""

    lower_bound: float | None = None
    """Lower bound on input values"""

    upper_bound: float | None = None
    """Upper bound on input values"""

    true_loss_weight: float = 0
    """TODO"""

    def __post_init__(self):
        if self.epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {self.epsilon}")
        if (self.num_steps <= 0) or (int(self.num_steps) != self.num_steps):
            raise ValueError(f"num_steps must be a positive integer, got {self.num_steps}")
        if self.step_size <= 0:
            raise ValueError(f"step_size must be positive, got {self.step_size}")
        if (self.lower_bound is not None) and (self.upper_bound is not None) and (self.lower_bound >= self.upper_bound):
            raise ValueError(f"lower_bound ({self.lower_bound}) must be < upper_bound ({self.upper_bound})")

    def _update_critic(
        self, 
        critic: LinearCritic,
        model: nn.Module,
        target_ds_adv: Dataset, 
        source_ds: Dataset, 
        critic_config: CriticTrainingConfig,
        target_ds_benign: Dataset | None = None, 
        loader_kwargs: dict[str, Any] | None = None
    ) -> tuple[LinearCritic, LinearCritic]:
        """Updates the critic using the complete target training data
        
        Args:
            critic: Critic model that is trained to maximize disagreement discrepancy.
            model: Model to evaluate.
            target_ds_adv: Adversarially perturbed examples to be included in the target training set
            source_ds: Benign source data used to train the critic.
            target_ds_benign: Additional benign target data to use when training the critic. The benign target data 
                is appended to the adversarially perturbed data, and randomly shuffled.
            loader_kwargs: Keyword arguments to use when instantiating DataLoaders for the source and target training 
                data.

        Returns:
            The trained critic (which may be an ensemble) and the best critic within the ensemble
        """
        if target_ds_benign is not None:
            target_ds = concatenate_datasets([target_ds_benign, target_ds_adv])
        else:
            target_ds = target_ds_adv
        target_ds.set_format('torch')
        
        loader_kwargs = loader_kwargs or {}
        source_train_loader = DataLoader(source_ds, **loader_kwargs) # type: ignore
        target_train_loader = DataLoader(target_ds, **loader_kwargs) # type: ignore

        critic, critic_metrics = train_critics(
            model, 
            critic, 
            self.exact_criterion, 
            self.surrogate_criterion, 
            source_train_loader, 
            target_train_loader, 
            critic_config,
            return_best=False
        )

        # Determine best critic
        source_exact_loss = critic_metrics.source_exact_loss[-1]
        target_exact_loss = critic_metrics.target_exact_loss[-1]
        disdis = target_exact_loss - source_exact_loss
        best_critic_idx = disdis.argmax()
        best_critic = critic.select_critic(best_critic_idx) # type: ignore
        return critic, best_critic

    def _loss(
        self, 
        inputs: torch.Tensor, 
        model: nn.Module, 
        best_critic: nn.Module, 
        labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Evaluate the contribution to the surrogate loss from the target inputs"""
        model_logits = model(inputs)
        model_probs = F.softmax(model_logits, dim=1)
        
        critic_logits = best_critic(inputs)
        # Agreement between model and critic
        loss = self.surrogate_criterion(critic_logits, model_probs, source=False).mean(0)
        
        # Disagreement between model and ground truth
        if (labels is not None) and (self.true_loss_weight != 0):
            loss += self.true_loss_weight * self.surrogate_criterion(model_logits, labels, source=True).mean(0)
        return loss

    def _project(self, original_inputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """Project each input onto an Lp norm-ball centered on the original input"""
        if self.norm != 'inf':
            raise NotImplementedError(f"norm={self.norm} is not implemented")
        delta = inputs - original_inputs
        delta = torch.clamp(delta, min=-self.epsilon, max=self.epsilon)
        return original_inputs + delta

    def _pgd_step(
        self, 
        batch: dict[str, Any], 
        model: nn.Module,
        best_critic: nn.Module,
        device: Device = None
    ) -> dict[str, Any]:
        """Perturb inputs in a batch to minimize the surrogate loss"""
        inputs = batch['input']
        labels = batch['label']

        original_inputs = batch.get('original_input', None)
        if original_inputs is None:
            # On first call save 'input' in 'original_input'
            original_inputs = inputs.detach().clone()
            batch['original_input'] = original_inputs

        # Signed gradient ascent step
        inputs = inputs.to(device)
        original_inputs = original_inputs.to(device)
        labels = labels.to(device)
        model = model.to(device)
        best_critic = best_critic.to(device)
        grad_cost = jacobian(lambda x: self._loss(x, model, best_critic, labels=labels), inputs)
        inputs = inputs + self.step_size * grad_cost.sign()
        
        # Project onto L-inf ball
        inputs = self._project(original_inputs, inputs)

        # Project onto valid input space
        if self.lower_bound is not None or self.upper_bound is not None:
            inputs = torch.clamp(inputs, self.lower_bound, self.upper_bound)
        batch['input'] = inputs.detach().cpu()
        return batch
        
    def run(
        self, 
        target_ds_adv: DatasetDict, 
        source_ds: Dataset, 
        model: nn.Module,
        critic: LinearCritic,
        critic_config: CriticTrainingConfig,
        target_ds_benign: Dataset | None = None, 
        batch_size: int | None = None,
        loader_kwargs: dict[str, Any] | None = None,
        device: Device = None,
        progress_bar: bool = True
    ) -> DatasetDict:
        """Run the attack
        
        Args:
            target_ds_adv: Target dataset to adversarially perturb containing the following splits:
                'train_attack': used to train the critic during the attack, and is discarded in the output.
                'train_eval': intended to be used to train the critic when estimating the error upper bound.
                'test_eval': intended to be used to estimate the error upper bound, given the critic trained on 
                    'train_eval'.
            source_ds: Benign source dataset used to train the critic.
            model: Model to evaluate.
            critic: Critic model that is trained to maximize disagreement discrepancy.
            critic_config: Training config for critic.
            target_ds_benign: Additional benign target data to use when training the critic. The benign target data 
                is appended to the adversarially perturbed data, and randomly shuffled.
            batch_size: Number of inputs to attack in one batch. Defaults to 1000.
            loader_kwargs: Keyword arguments to use when instantiating DataLoaders for the source and target training 
                data.
            device: Device used to compute adversarial petrubations.
            progress_bar: Whether to show a progress bar
            
        Returns:
            The adversarially perturbed 'train_eval' and 'test_eval' splits from the `target_ds_adv` dataset.
        """
        model = model.eval()

        critic, best_critic = self._update_critic(
            critic, 
            model, 
            target_ds_adv['train_attack'], 
            source_ds, 
            critic_config,
            target_ds_benign=target_ds_benign, 
            loader_kwargs=loader_kwargs
        )
        
        pb = tqdm(range(self.num_steps), disable=not progress_bar, desc="Attack")
        for step in pb:
            # Update target data
            target_ds_adv = target_ds_adv.map(
                lambda x: self._pgd_step(x, model, best_critic, device=device), 
                batched=True, 
                batch_size=batch_size, 
                desc="Perturb"
            )
            
            # Cleanup all but the currently used cache files
            target_ds_adv.cleanup_cache_files()
            
            # Update critic
            critic, best_critic = self._update_critic(
                critic, 
                model, 
                target_ds_adv['train_attack'].remove_columns('original_input'), 
                source_ds, 
                critic_config,
                target_ds_benign=target_ds_benign, 
                loader_kwargs=loader_kwargs
            )
        
        # Original inputs are no longer needed
        target_ds_adv = target_ds_adv.remove_columns('original_input')

        # Discard 'train_attack' split in the output
        return DatasetDict({
            'train_eval': target_ds_adv['train_eval'],
            'test_eval': target_ds_adv['test_eval'],
        })