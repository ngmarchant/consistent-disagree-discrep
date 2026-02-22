from datasets import load_dataset, Dataset
from typing import Any


def load_officehome(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None,
    **kwargs
) -> Dataset:
    """Load the Office Home dataset
    
    Args:
        config: Dictionary with the following optional keys:
            'domain': A set of strings specifying which domains to load. The possible domains are {'Art', 'Clipart', 
                'Product', 'Real World'}. If not present, all domains are loaded.
            'remove_metadata': A boolean. If True, all features except 'image' and 'label' are dropped. Otherwise 
                the additional features are not removed.
            'unlabeled': A boolean. If True, the 'label' feature is dropped. Otherwise the 'label' is not removed.
        cache_dir: 
    
    Returns:
        datasets.Dataset: The loaded dataset
    """
    if config is None:
        config = {}
    
    dataset = load_dataset("flwrlabs/office-home", cache_dir=cache_dir, split='train')
    
    domain = config.get('domain', None)
    if domain is not None:
        dataset = dataset.filter(lambda x: x['domain'] in domain)

    if config.get('remove_metadata', False):
        dataset = dataset.remove_columns('domain')
    
    if config.get('unlabeled', False):
        dataset = dataset.remove_columns('label')
    
    return dataset # type: ignore

