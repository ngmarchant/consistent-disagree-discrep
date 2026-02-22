from torch.utils.data import DataLoader
from torch import nn
import torch
from torch.types import Device
from typing import Self, Any
from tqdm import tqdm 
from math import sqrt, log
from dataclasses import dataclass, field, fields
from .loss import DisDisLoss
from .train import test


@dataclass
class CriticTrainingConfig:
    """Configuration for critic training"""
    
    num_epochs: int = 100
    """Number of epochs"""    
    
    optimizer_cls: type[torch.optim.Optimizer] = torch.optim.AdamW
    """Optimizer class to use"""
    
    optimizer_kwargs: dict[str, Any] | None = None
    """Keyword arguments to instantiate optimizer"""
    
    device: Device = None
    """Torch device"""

    progress_bar: bool = True
    """Whether to display progress bar"""

    def __post_init__(self):
        if (self.num_epochs <= 0) or (int(self.num_epochs) != self.num_epochs):
            raise ValueError(f"num_epochs must be a positive integer, got {self.num_epochs}")


class LinearCritic(nn.Module):
    """
    
    Args:
        base: Base feature extractor or classifier. Output must be a 2D tensor of shape (batch_size, out_dim).
        out_dim: Number of dimensions in output of 'base' module.
        num_classes: Number of classes.
        num_critics: Number of critics. If not None, the module returns logits for multiple critics in a 3D tensor of 
            shape (batch_size, num_critics, num_classes). If None, returns logits for a single critic in a 2D tensor of 
            shape (batch_size, num_classes).

    """
    def __init__(
            self, 
            base: nn.Module, 
            out_dim: int, 
            num_classes: int, 
            num_critics: int | None = None
    ) -> None:
        super().__init__()
        if any([param.requires_grad for param in base.parameters()]):
            raise ValueError("'base' module contains differentiable parameters")
        self.base = base
        self.out_dim = out_dim
        self.num_critics = num_critics
        self.num_classes = num_classes
        out_features = num_critics * num_classes if num_critics is not None else num_classes
        self.linear = nn.Linear(out_dim, out_features, bias=True)
    
    def select_critic(self, critic_idx: int) -> Self:
        """Remove all critics except the selected one. The module will then return logits in a 2D tensor of 
        shape (batch_size, num_classes).
        """
        if self.num_critics is None:
            raise RuntimeWarning("Module does not contain multiple critics")
        if critic_idx < 0 or critic_idx >= self.num_critics:
            raise ValueError(f"'critic_idx' must be an integer in the range [0, {self.num_critics - 1}]")
        best_critic = LinearCritic(self.base, self.out_dim, self.num_classes, num_critics=None)
        best_critic.linear.weight = nn.Parameter(self.linear.weight.reshape((self.num_critics, self.num_classes, -1))[critic_idx])
        best_critic.linear.bias = nn.Parameter(self.linear.bias.reshape((self.num_critics, self.num_classes))[critic_idx])
        return best_critic

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        base_output = self.base(input)
        output = self.linear(base_output)
        output_shape = output.shape
        if self.num_critics is None:
            return output
        return output.reshape(output_shape[:-1] + (self.num_critics, self.num_classes))


@dataclass
class CriticTrainingMetrics:
    source_exact_loss: list[torch.Tensor] = field(default_factory=list)
    source_surrogate_loss: list[torch.Tensor] = field(default_factory=list)
    target_exact_loss: list[torch.Tensor] = field(default_factory=list)
    target_surrogate_loss: list[torch.Tensor] = field(default_factory=list)

    def select_critic(self, idx) -> None:
        cls_fields = fields(self.__class__)
        for field in cls_fields:
            new_val = [m[idx] for m in getattr(self, field.name)]
            setattr(self, field.name, new_val)


def train_critics(
    model: nn.Module,
    critic: LinearCritic, 
    exact_criterion: nn.Module,
    surrogate_criterion: DisDisLoss,
    source_loader: DataLoader, 
    target_loader: DataLoader,
    config: CriticTrainingConfig,
    return_best: bool = True
) -> tuple[LinearCritic, CriticTrainingMetrics]:
    if surrogate_criterion.reduction != "none":
        raise ValueError("'reduction' attribute of 'surrogate_criterion' must be set to 'none'")
    if not hasattr(exact_criterion, "reduction") or exact_criterion.reduction != "none":
        raise ValueError("'exact_criterion' must have attribute 'reduction' set to 'none'")
    
    model.eval()
    model.to(config.device)
    critic.base.eval()
    critic.to(config.device)
    num_critics = critic.num_critics if critic.num_critics is not None else 1    
    
    optimizer_kwargs = config.optimizer_kwargs or {}
    optimizer = config.optimizer_cls(critic.parameters(), **optimizer_kwargs)

    metrics = CriticTrainingMetrics()

    progress_epoch = tqdm(range(config.num_epochs), disable=not config.progress_bar, desc='Train critic epoch', leave=True)
    for epoch in progress_epoch:
        source_exact_loss = torch.zeros(num_critics, dtype=torch.float, device=config.device)
        target_exact_loss = torch.zeros(num_critics, dtype=torch.float, device=config.device)
        source_surrogate_loss = torch.zeros(num_critics, dtype=torch.float, device=config.device)
        target_surrogate_loss = torch.zeros(num_critics, dtype=torch.float, device=config.device)
        source_size = 0
        target_size = 0

        progress_batches = tqdm(zip(source_loader, target_loader), disable=True, total=len(source_loader), desc='Train critic batch', leave=False)
        for source_batch, target_batch in progress_batches:
            source_inputs = source_batch['input'].to(config.device)
            target_inputs = target_batch['input'].to(config.device)
            
            # If drop_last is False for either dataloader, last batch may have different size for source versus target. 
            batch_size = min(source_inputs.size(0), target_inputs.size(0))
            source_inputs = source_inputs[:batch_size,]
            target_inputs = target_inputs[:batch_size,]

            with torch.no_grad():
                source_logits = model(source_inputs)
                source_preds = source_logits.argmax(1)
                target_logits = model(target_inputs)
                target_preds = target_logits.argmax(1)

            optimizer.zero_grad()
            critic_source_logits = critic(source_inputs)
            critic_target_logits = critic(target_inputs)
            
            batch_source_surrogate_loss = surrogate_criterion(
                critic_source_logits.flatten(end_dim=1), 
                source_preds.unsqueeze(-1).expand(-1, num_critics).flatten(end_dim=1),
                source=True
            )

            batch_target_surrogate_loss = surrogate_criterion(
                critic_target_logits.flatten(end_dim=1), 
                target_preds.unsqueeze(-1).expand(-1, num_critics).flatten(end_dim=1),
                source=False
            )
            
            batch_surrogate_loss = batch_source_surrogate_loss.mean() + batch_target_surrogate_loss.mean()

            batch_surrogate_loss.backward()
            optimizer.step()

            batch_source_exact_loss = exact_criterion(
                critic_source_logits.flatten(end_dim=1),
                source_preds.unsqueeze(-1).expand(-1, num_critics).flatten(end_dim=1)
            ).detach()

            batch_target_exact_loss = exact_criterion(
                critic_target_logits.flatten(end_dim=1),
                target_preds.unsqueeze(-1).expand(-1, num_critics).flatten(end_dim=1)
            ).detach()

            source_exact_loss += batch_source_exact_loss.reshape(-1, num_critics).sum(0)
            target_exact_loss += batch_target_exact_loss.reshape(-1, num_critics).sum(0)
            source_surrogate_loss += batch_source_surrogate_loss.detach().reshape(-1, num_critics).sum(0)
            target_surrogate_loss += batch_target_surrogate_loss.detach().reshape(-1, num_critics).sum(0)
            source_size += source_inputs.shape[0]
            target_size += target_inputs.shape[0]

        metrics.source_exact_loss.append(source_exact_loss / source_size)
        metrics.target_exact_loss.append(target_exact_loss / target_size)
        metrics.source_surrogate_loss.append(source_surrogate_loss / source_size)
        metrics.target_surrogate_loss.append(target_surrogate_loss / target_size)
    
    if return_best:
        disdis = metrics.target_exact_loss[-1] - metrics.source_exact_loss[-1]
        best_critic_idx = disdis.argmax()
        critic = critic.select_critic(best_critic_idx)
        metrics.select_critic(best_critic_idx)
    
    return critic, metrics


def evaluate_critics(
    model: nn.Module,
    critic: LinearCritic,
    exact_criterion: nn.Module,
    surrogate_criterion: nn.Module,
    loader: DataLoader, 
    device: Device = None
) -> tuple[torch.Tensor, torch.Tensor] | tuple[float, float]:
    if surrogate_criterion.reduction != "none":
        raise ValueError("'reduction' attribute of 'surrogate_criterion' must be set to 'none'")
    if not hasattr(exact_criterion, "reduction") or exact_criterion.reduction != "none":
        raise ValueError("'exact_criterion' must have attribute 'reduction' set to 'none'")

    model.eval()
    model.to(device)
    critic.base.eval()
    critic.to(device)
    num_critics = critic.num_critics if critic.num_critics is not None else 1

    with torch.no_grad():
        size = len(loader.dataset)
        exact_loss = torch.zeros(num_critics, device=device)
        surrogate_loss = torch.zeros(num_critics, device=device)

        for batch in loader:
            inputs = batch['input'].to(device)
            logits = model(inputs)
            preds = logits.argmax(1)
            critic_logits = critic(inputs)
            if critic.num_critics is None:
                critic_logits = critic_logits.unsqueeze(1)
            exact_loss += exact_criterion(
                critic_logits.flatten(end_dim=1),
                preds.unsqueeze(-1).expand(-1, num_critics).flatten(end_dim=1)
            ).reshape(-1, num_critics).sum(0)
            surrogate_loss += surrogate_criterion(
                critic_logits.flatten(end_dim=1),
                preds.unsqueeze(-1).expand(-1, num_critics).flatten(end_dim=1)
            ).reshape(-1, num_critics).sum(0)

        exact_loss /= size
        surrogate_loss /= size
    
    if critic.num_critics is None:
        exact_loss = exact_loss[0].item()
        surrogate_loss = surrogate_loss[0].item()
    
    return exact_loss, surrogate_loss


@dataclass
class Dis2Result:
    """Result of disagreement discrepancy"""
    
    target_error_ub: float
    """High probability upper bound on the error of the model on the target distribution"""

    target_error_est: float
    """Estimated error of the model on the target distribution (excluding sample error)"""
    
    source_error: float
    """Error of the model on the source dataset"""
    
    disdis_est: float
    """Estimated maximal disagreement discrepancy over a hypothesis class of critics"""
    
    epsilon: float
    """Sample error term"""

    cum_l1_ratio: float | None
    """Minimum disagreement achieved on the source, divided by the cumulative sum of absolute differences in disagreement across all epochs until the maximum is achieved (see Appendix C of RG23)"""

    critic_metrics: CriticTrainingMetrics
    """Metrics recorded during training of the critic"""


def compute_cum_l1_ratio(error_trace: list[torch.Tensor]) -> float:
    error_trace_tensor = torch.as_tensor(error_trace)
    i = error_trace_tensor.argmin()
    numerator = error_trace_tensor[i]
    error_trace_tensor = error_trace_tensor[0:(i + 1)]
    denominator = error_trace_tensor[0] + error_trace_tensor.diff().abs().sum()
    return (numerator / denominator).item()


def dis2(
    source_test: DataLoader,
    target_test: DataLoader,
    source_train: DataLoader | None, 
    target_train: DataLoader | None, 
    model: nn.Module,
    critic: LinearCritic,
    exact_criterion: nn.Module, 
    surrogate_criterion: DisDisLoss,
    config: CriticTrainingConfig,
    delta: float = 0.01, 
) -> Dis2Result:  
    """Estimate an upper bound on the error of a model using disagreement discrepancy

    Args:
        source_test, target_test: DataLoaders for the source/target datasets used to estimate the upper 
            bound.
        source_train, target_train: DataLoaders for the source/target datasets used to train a critic 
            that maximizes a surrogate for disagreement discrepancy.
        model: Model to evaluate.
        critic: Critic model that is trained to maximize disagreement discrepancy. If `source_train` and 
            `target_train` are not provided, the critic is assumed to be trained already.
        exact_criterion: Loss function for disagreement discrepancy.
        surrogate_criterion: Surrogate loss functions for disagreement discrepancy.
        config: Specifies the configuration to use when training the critic.
        delta: Probability that the bound on performance fails to hold.

    Returns:
        A tuple containing:
            - upper bound on the error
            - error on the test source data
            - maximum disagreement discrepancy
            - sampling error term
            - a dictionary containing other statistics related to the critic.
    """
    num_source, num_target = len(source_test.dataset), len(target_test.dataset)
    epsilon = sqrt((num_source + 4 * num_target) * log(1. / delta) / (2 * num_target * num_source))

    if source_train is not None and target_train is not None:
        best_critic, critic_metrics = train_critics(
            model, critic, exact_criterion, surrogate_criterion, source_train, target_train, config, return_best=True
        )
        cum_l1_ratio = compute_cum_l1_ratio(critic_metrics.source_exact_loss)
    else:
        source_exact_loss, source_surrogate_loss = evaluate_critics(
            model, critic, exact_criterion, surrogate_criterion.source, source_test, device=config.device
        )
        target_exact_loss, target_surrogate_loss = evaluate_critics(
            model, critic, exact_criterion, surrogate_criterion.target, target_test, device=config.device
        )
        critic_metrics = CriticTrainingMetrics(
            source_exact_loss=[torch.tensor(source_exact_loss)],
            target_exact_loss=[torch.tensor(target_exact_loss)],
            source_surrogate_loss=[torch.tensor(source_surrogate_loss)],
            target_surrogate_loss=[torch.tensor(target_surrogate_loss)]
        )
        cum_l1_ratio=None
    
    disdis_est = (critic_metrics.target_exact_loss[-1] - critic_metrics.source_exact_loss[-1]).item()

    with torch.no_grad():
        source_error = test(
            model, source_test, exact_criterion, device=config.device, progress_bar=False
        )

    return Dis2Result(
        target_error_ub=source_error + disdis_est + epsilon,
        target_error_est=source_error + disdis_est,
        source_error=source_error,
        disdis_est=disdis_est,
        epsilon=epsilon,
        cum_l1_ratio=cum_l1_ratio,
        critic_metrics=critic_metrics
    )