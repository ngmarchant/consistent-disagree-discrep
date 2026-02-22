import torch.nn as nn
from torch import Tensor
import torch
import torch.nn.functional as F
from typing import Literal


class DisDisLoss(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        target: nn.Module,
        reduction: str = "none",
    ) -> None:
        super().__init__()
        self.source = source
        self.target = target

        if not hasattr(source, "reduction") or source.reduction != reduction:
            raise ValueError(f"'source' must have a 'reduction' attribute set to {reduction}")
        if not hasattr(target, "reduction") or target.reduction != reduction:
            raise ValueError(f"'target' must have a 'reduction' attribute set to {reduction}")
        
        self.reduction = reduction
    
    def forward(self, input: Tensor, target: Tensor, source: bool) -> Tensor:
        if source:
            return self.source(input, target)
        return self.target(input, target)


class DisagreementLogLoss(nn.Module):
    """Rosenfeld and Garg's Disagreement Loss

    Note that we generalize to allow for a `target` that contains probability scores for each class. To enable
    gradients with respect to `target` in this case, we use the Gumbel softmax trick.
    """
    def __init__(
        self,
        reduction: str = "none",
    ) -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        num_classes = input.size(1)
        if target.ndim == 2:
            # Target is probability distribution
            log_prob = target.log()
            target = F.gumbel_softmax(log_prob, tau=1, hard=True)
            target = torch.matmul(target, torch.arange(num_classes, device=target.device, dtype=target.dtype)).long()
            # Not differentiable
            #preds = target.argmax(1)
        
        #agree_logits = torch.gather(input, 1, target.unsqueeze(1))
        #logit_margin = (num_classes * agree_logits - input.sum(1, keepdim=True)) / (num_classes - 1)
        agree_logits = input.gather(1, target.unsqueeze(1))[:, 0]
        logit_margin = (agree_logits.unsqueeze(1) - input).sum(1) / (num_classes - 1)
        loss = logit_margin.exp().log1p()
        #loss = loss.squeeze(1)

        match self.reduction:
            case "mean":
                return loss.mean(0)
            case "sum":
                return loss.sum(0)
            case "none":
                return loss
            case _:
                raise ValueError(f"Invalid reduction mode: {self.reduction}. Must be one of ['mean', 'sum', 'none'].")


class DisagreementCrossEntropyLoss(nn.CrossEntropyLoss):
    """Ginsberg, Liang and Krishnan's Disagreement Loss

    Note that we generalize to allow for a `target` that contains probability scores for each class. In this case, 
    there are multiple ways to "invert" the class probabilities. The "uniform" method corresponds most closely to 
    the paper, but we have to use the Gumbel softmax trick to enable gradients.
    """
    def __init__(
        self,
        invert_method: Literal['uniform', 'additive', 'ratio'] = 'additive',
        weight: Tensor | None = None,
        size_average=None,
        ignore_index: int = -100,
        reduce=None,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(weight, size_average, ignore_index, reduce, reduction, label_smoothing)
        self.invert_method = invert_method

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        C = input.size(0) if input.ndim == 1 else input.size(1)
        if input.shape != target.shape:
            # Target contains class indices. Invert using uniform method. 
            target = 1 - F.one_hot(target, C).to(input.dtype)
        else:
            # Target contains class probabilities.
            match self.invert_method:
                case 'uniform':
                    # Ensure differentiable
                    target = F.gumbel_softmax(target.log(), tau=1, hard=True)
                    target = 1 - target
                case 'additive':
                    target = 1 - target
                case 'ratio':
                    target = 1 / target
        target /= target.sum(1, keepdim=True)
        return F.cross_entropy(
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )


class NewDisagreementCrossEntropyLoss(nn.Module):
    """Our proposed disagreement loss, to be paired with the cross-entropy (agreement) loss"""
    def __init__(
        self,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        
        C = input.size(0) if input.ndim == 1 else input.size(1)
        if input.shape != target.shape:
            # Target contains class indices. Invert using uniform method. 
            target_one_hot = F.one_hot(target, C).to(input.dtype)
            target = target_one_hot / target_one_hot.sum(dim=1, keepdim=True)
        else:
            # Target contains class probabilities.
            # Ensure differentiable
            target_one_hot = F.gumbel_softmax(target.log(), tau=1, hard=True)
        
        input_logsumexp = input.logsumexp(dim=1)
        log_prob_input_pred = (input * target_one_hot).sum(dim=1) - input_logsumexp
        b = input.amax(dim=1, keepdim=True)
        input_rest_logsumexp = b + ((input - b).exp() * (1 - target_one_hot)).sum(dim=1, keepdim=True).log()
        log_prob_input_rest = input_rest_logsumexp.squeeze(1) - input_logsumexp
        loss = - log_prob_input_pred * (target * (1 - target_one_hot)).sum(dim=1) - \
            log_prob_input_rest * (target * target_one_hot).sum(dim=1)
        
        match self.reduction:
            case "mean":
                return loss.mean(0)
            case "sum":
                return loss.sum(0)
            case "none":
                return loss
            case _:
                raise ValueError(f"Invalid reduction mode: {self.reduction}. Must be one of ['mean', 'sum', 'none'].")


class ZeroOneLoss(nn.Module):
    def __init__(
        self,
        reduction: str = "none",
    ) -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if input.ndim != 2:
            raise ValueError(f"'input' contains {input.ndim} dimensions, but must be 2-dimensional")
        if target.ndim > 2 or target.ndim < 1:
            raise ValueError(f"'target' contains {input.ndim} dimensions, but must be 1- or 2-dimensional")
        if input.size() == target.size():
            target = target.argmax(1)
        preds = input.argmax(1)
        loss = (preds != target).float()
        
        match self.reduction:
            case "mean":
                return loss.mean(0)
            case "sum":
                return loss.sum(0)
            case "none":
                return loss
            case _:
                raise ValueError(f"Invalid reduction mode: {self.reduction}. Must be one of ['mean', 'sum', 'none'].")