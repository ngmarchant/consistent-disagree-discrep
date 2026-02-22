import pandas as pd
from datasets import Dataset, Image, ClassLabel
import numpy as np
from .util import download

from typing import Any


CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
URL_IMAGES = "https://github.com/modestyachts/CIFAR-10.1/raw/refs/heads/master/datasets/cifar10.1_v6_data.npy"
URL_LABELS = "https://github.com/modestyachts/CIFAR-10.1/raw/refs/heads/master/datasets/cifar10.1_v6_labels.npy"    


def load_cifar10_1(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None, 
    timeout: int | None = None,
    **kwargs
) -> Dataset:
    """Load the CIFAR10.1 v6 dataset
    
    Args:
        config: Dictionary with the following optional keys:
            'unlabeled': A boolean. If True, the 'label' feature is dropped. Otherwise the 'label' is not removed.
        cache_dir: 
        timeout: Time allowed for the download to complete in seconds. A value of zero or None disables the timeout.
    
    Returns:
        datasets.Dataset: The loaded dataset
    """
    if config is None:
        config = {}
    
    files = download("modestyachts/CIFAR-10.1", [URL_IMAGES, URL_LABELS], cache_dir=cache_dir, timeout=timeout)
    images = np.load(files[0], allow_pickle=True).astype(np.uint8)
    labels = np.load(files[1], allow_pickle=True)
    labels = np.asarray(CLASS_NAMES)[labels]  # cast to string

    dataset = Dataset.from_dict({'image': images, 'label': labels})
    dataset = dataset.cast_column('label', ClassLabel(names = CLASS_NAMES))

    if config.get('unlabeled', False):
        dataset = dataset.remove_columns('label')
    
    return dataset.cast_column('image', Image())