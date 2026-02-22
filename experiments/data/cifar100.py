from datasets import load_dataset, Dataset

from typing import Any


def load_cifar100(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None,
    **kwargs
) -> Dataset:
    """Load the CIFAR100 dataset
    
    Args:
        config: Dictionary with the following optional keys:
            'split': A string specifying which split to load. Valid values are 'train' or 'test'. Defaults to 
                'train' if not specified.
            'unlabeled': A boolean. If True, the 'label' feature is dropped. Otherwise the 'label' is not removed.
        cache_dir: 
    
    Returns:
        datasets.Dataset: The loaded dataset
    """
    if config is None:
        config = {}
    
    split = config.get('split', 'train')
    if not (split in ('train', 'test')):
        raise ValueError(f"'split'={split} is invalid.")
    
    dataset = load_dataset("uoft-cs/cifar100", split=split, cache_dir=cache_dir)
    dataset = dataset.rename_columns({'img': 'image', 'fine_label': 'label'})
    
    if config.get('unlabeled', False):
        dataset = dataset.remove_columns('label')
    
    return dataset # type: ignore
