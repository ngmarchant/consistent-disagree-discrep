from datasets import load_dataset, Dataset
import aiohttp

from typing import Any


def load_cifar100c(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None,
    **kwargs
) -> Dataset:
    """Load the CIFAR100-C dataset
    
    Args:
        config: Dictionary with the following optional keys:
            'corruption_name': A string specifying which corruptions to load. Valid values are {"zoom_blur", 
                "speckle_noise", "spatter", "snow", "shot_noise", "saturate", "pixelate", "motion_blur", 
                "jpeg_compression", "impulse_noise", "glass_blur", "gaussian_noise", "gaussian_blur", "frost", "fog", 
                "elastic_transform", "defocus_blur", "contrast", "brightness"}. 
            'corruption_level': An integer specifying which severity levels to load. Valid values are in the set 
                {1, 2, ..., 5}.
            'unlabeled': A boolean. If True, the 'label' feature is dropped. Otherwise the 'label' is not removed.
        cache_dir: 
    
    Returns:
        datasets.Dataset: The loaded dataset
    """
    if config is None:
        config = {}
    
    corruption_name = config.get('corruption_name')
    
    dataset = load_dataset("randall-lab/cifar100-c", split="test", trust_remote_code=True, cache_dir=cache_dir, storage_options={'client_kwargs': {'timeout': aiohttp.ClientTimeout(total=3600)}})
    
    corruption_name = config.get('corruption_name', None)
    if (corruption_name is not None) and isinstance(corruption_name, str):
        corruption_name = {corruption_name}
    corruption_level = config.get('corruption_level', None)
    if (corruption_level is not None) and isinstance(corruption_level, int):
        corruption_level = {corruption_level}
    if (corruption_level is not None) or (corruption_name is not None):
        def f(x):
            clause = True
            if corruption_level is not None:
                clause = clause and (x['corruption_level'] in corruption_level)
            if corruption_name is not None:
                clause = clause and (x['corruption_name'] in corruption_name)
            return clause
        dataset = dataset.filter(f)

    if config.get('unlabeled', False):
        dataset = dataset.remove_columns('label')
    
    return dataset # type: ignore
