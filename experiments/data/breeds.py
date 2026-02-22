from datasets import Dataset, Image, ClassLabel
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
from .breeds_helpers import make_entity13, make_entity30, make_living17, make_nonliving26, setup_breeds
from typing import Any


def gen_examples(root: str | Path, split: str):
    split_path = Path(root) / split
    image_paths = split_path.glob( '*/*.JPEG')
    for image_path in image_paths:
        yield {'image': str(image_path), 'label': image_path.parent.stem}


def load_breeds(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None, 
    **kwargs
) -> Dataset:
    """Load the BREEDs dataset
    
    Args:
        config: Dictionary with the following optional keys:
            'name': A string specifying which benchmark BREEDs dataset to load. Must be 'entity13', 'entity30', 
                'living17' or 'nonliving26'.
            'subpopulation': An integer or set of integers specifying which subpopultations to load. Valid values 
                are 1 or 2. Defaults to both if not specified.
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

    name = config.get("name", None)
    if name is None:
        raise ValueError("'name' must be specified in config")
    
    subpopulation = config.get('subpopulation', {1, 2})
    if isinstance(subpopulation, int):
        subpopulation = {subpopulation}

    split = config.get('split', 'train')
    unlabeled = config.get('unlabeled', False)

    with TemporaryDirectory() as info_dir:
        setup_breeds(info_dir)
        if name == 'living17':
            ret = make_living17(info_dir, split="rand")
        elif name == 'nonliving26':
            ret = make_nonliving26(info_dir, split="rand")
        elif name == 'entity30':
            ret = make_entity30(info_dir, split="rand")
        elif name == 'entity13':
            ret = make_entity13(info_dir, split="rand")
        else:
            raise ValueError(f"'name'={name} is not supported")
    
    _, subclass_split, label_map = ret

    old_to_new_class_idx = defaultdict(list)
    for i in subpopulation:
        for new_index, old_indices in enumerate(subclass_split[i - 1]):
            for old_index in old_indices:
                old_to_new_class_idx[old_index] = new_index

    old_class_idx = sorted(old_to_new_class_idx.keys())
    new_class_idx = sorted(set(old_to_new_class_idx.values()))
    new_class_names = [label_map[i] for i in new_class_idx]
    
    def relabel(example):
        example['label'] = old_to_new_class_idx.get(example['label'], -1)
        return example
    
    dataset = (
        Dataset.from_generator(gen_examples, gen_kwargs={'root': cache_dir, 'split': split}, split=split)
        .class_encode_column('label')
        .filter(lambda example: example['label'] in old_class_idx)
        .map(relabel)
        .cast_column('label', ClassLabel(names=new_class_names))
        .cast_column('image', Image())
    )

    if config.get('unlabeled', False):
        dataset = dataset.remove_columns('label')
    
    return dataset
