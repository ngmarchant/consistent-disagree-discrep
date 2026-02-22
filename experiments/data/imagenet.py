from datasets import Dataset, Image, ClassLabel
from pathlib import Path
from collections import defaultdict
from typing import Any


def gen_examples(root: str | Path, split: str):
    split_path = Path(root) / split
    image_paths = split_path.glob( '*/*.JPEG')
    for image_path in image_paths:
        yield {'image': str(image_path), 'label': image_path.parent.stem}


def load_imagenet(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None, 
    **kwargs
) -> Dataset:
    """Load the ImageNetv1 dataset
    
    Args:
        config: Dictionary with the following optional keys:
            'split': A string specifying which split to load. Valid values are 'train' or 'val'. Defaults to 
                'train' if not specified.
            'unlabeled': A boolean. If True, the 'label' feature is dropped. Otherwise the 'label' is not removed.
        cache_dir: Root directory for ImageNetv1. Must contain directories 'test', 'train', 'val' corresponding to 
            the splits. 
    
    Returns:
        datasets.Dataset: The loaded dataset
    """
    if config is None:
        config = {}

    split = config.get('split', 'train')
    unlabeled = config.get('unlabeled', False)

    dataset = (
        Dataset.from_generator(gen_examples, gen_kwargs={'root': cache_dir, 'split': split}, split=split)
        .class_encode_column('label')
        .cast_column('image', Image())
    )

    if config.get('unlabeled', False):
        dataset = dataset.remove_columns('label')
    
    return dataset
