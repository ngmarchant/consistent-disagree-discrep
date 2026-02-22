import torch
import torch.nn as nn
from torch.types import Device
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from typing import Callable, Type
from tqdm import tqdm

from typing import Any

def train_step(
        model: nn.Module, 
        dataloader: DataLoader, 
        surrogate_criterion: nn.Module, 
        exact_criterion: nn.Module,
        optimizer: Optimizer, 
        device: Device = None, 
        progress_bar: bool = True,
    ) -> tuple[nn.Module, float, float]:
    surrogate_loss = 0.0
    exact_loss = 0.0
    num_instances = 0

    model.to(device=device)
    model.train()

    pbar = tqdm(dataloader, disable=not progress_bar, total=len(dataloader))
    for batch in pbar:
        inputs = batch['input'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = surrogate_criterion(outputs, labels).mean()
        loss.backward()
        optimizer.step()

        num_instances += inputs.size(0)
        surrogate_loss += loss.item() * inputs.size(0)
        exact_loss += exact_criterion(outputs, labels).mean().item() * inputs.size(0)
        
        pbar.set_postfix({'Loss': surrogate_loss / num_instances, 'Err': exact_loss / num_instances})

    surrogate_loss = surrogate_loss / num_instances
    exact_loss = exact_loss / num_instances
    
    return model, surrogate_loss, exact_loss

def test(
        model: nn.Module, 
        dataloader: DataLoader, 
        criterion: nn.Module, 
        device: Device = None, 
        progress_bar: bool = True,
    ) -> float:
        test_loss = 0.0
        test_total = 0

        model.to(device=device)
        model.eval()

        with torch.no_grad():
            for batch in tqdm(dataloader, disable=not progress_bar, total=len(dataloader), leave=False):
                inputs = batch['input'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels).mean()

                test_loss += loss.item() * inputs.size(0)
                test_total += inputs.size(0)

        test_loss = test_loss / test_total

        return test_loss


def train(
        model: nn.Module, 
        dataloader: DataLoader, 
        surrogate_criterion: nn.Module, 
        exact_criterion: nn.Module,
        num_epochs: int, 
        optimizer_cls: Type[Optimizer] = torch.optim.SGD,
        optimizer_kwargs: dict[str, Any] | None = None,
        lr_scheduler_cls: Type[LRScheduler] | None = None,
        lr_scheduler_kwargs: dict[str, Any] | None = None,
        get_save_path: Callable[[int], str] | None = None,
        device: Device = None, 
        progress_bar: bool = True,
        save_interval: int = 5
    ):
    surrogate_losses = []
    exact_losses = []
    optimizer_kwargs = optimizer_kwargs or {}
    optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)
    lr_scheduler_kwargs = lr_scheduler_kwargs or {}
    scheduler = None
    if lr_scheduler_cls is not None:
        scheduler = lr_scheduler_cls(optimizer, **lr_scheduler_kwargs)
    
    pbar = tqdm(range(num_epochs), disable=not progress_bar)
    for epoch in pbar:
        model, surrogate_loss, exact_loss = \
            train_step(model, dataloader, surrogate_criterion, exact_criterion, optimizer, device=device, progress_bar=progress_bar)

        if scheduler is not None:
            scheduler.step()

        surrogate_losses.append(surrogate_loss)
        exact_losses.append(exact_loss)

        if ((epoch + 1) % save_interval == 0) and (get_save_path is not None):
            torch.save(model.state_dict(), get_save_path(epoch+1))

    return model, surrogate_losses, exact_losses