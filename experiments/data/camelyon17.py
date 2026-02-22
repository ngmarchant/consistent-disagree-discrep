import pandas as pd
from datasets import Dataset, Image, ClassLabel
from pathlib import Path
from .util import _download_and_extract

from typing import Any

URL = "https://worksheets.codalab.org/rest/bundles/0xe45e15f39fb54e9d9e919556af67aabe/contents/blob/"


def _load_metadata(path: str | Path) -> pd.DataFrame:
    
    path = Path(path)

    df = pd.read_csv(path, index_col=0, dtype='Int32')

    # Add image column containing path to image file
    patient_padded = df['patient'].astype(str).str.zfill(3)
    node_str = df['node'].astype(str)
    x_coord_str = df['x_coord'].astype(str)
    y_coord_str = df['y_coord'].astype(str)
    
    df.loc[:, 'image'] = (str(path.parent) + '/patches/patient_' + patient_padded + '_node_' + node_str + 
                          '/patch_patient_' + patient_padded + '_node_' + node_str + 
                          '_x_' + x_coord_str + '_y_' + y_coord_str + '.png')

    return df


def _configure(metadata: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    
    # Rename 'tumor' to 'label' as this is the convention for the Datasets library
    metadata.rename(columns={'tumor': 'label'}, inplace=True)

    # Select rows to include
    center = config.get('center')
    if center is not None:
        center = [i - 1 for i in center]  # centers are zero-indexed in metadata.csv
        metadata = metadata[metadata['center'].isin(center)].copy()
    
    split = config.get('split')
    if split is not None:
        if split == 'train':
            split = 0
        elif split == 'test':
            split = 1
        else:
            raise ValueError(f"'split'={split} is invalid")
        metadata = metadata[metadata['split'] == split].copy()

    if config.get('remove_metadata', False):
        # Keep only image and label
        metadata = metadata[['image', 'label']]

    if config.get('unlabeled', False):
        # Remove label
        metadata.drop(columns='label', inplace=True)

    return metadata
    


def load_camelyon17(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None, 
    timeout: int | None = None,
    **kwargs
) -> Dataset:
    """Load the Camelyon17 dataset
    
    Args:
        config: Dictionary with the following optional keys:
            'center': A set of integers specifying which centers (hospitals) to load. The centers are identified by 
                integers in the set {1, 2, 3, 4, 5}. If not present, all centers are loaded.
            'split': A string specifying which split to load for each center. Must be either 'train' or 'test'. If 
                not present, both splits are loaded.
            'remove_metadata': A boolean. If True, all features except 'image' and 'label' are dropped. Otherwise 
                the additional feautres are not removed.
            'unlabeled': A boolean. If True, the 'label' feature is dropped. Otherwise the 'label' is not removed.
        cache_dir: 
        timeout: Time allowed for the download to complete in seconds. A value of zero or None disables the timeout.
    
    Returns:
        datasets.Dataset: The loaded dataset
    """
    if config is None:
        config = {}
    files = _download_and_extract("wilds/camelyon17_v1.0", URL, cache_dir=cache_dir, timeout=timeout)
    
    metadata_path = Path(files) / 'metadata.csv' # type: ignore
    metadata = _load_metadata(metadata_path)
    
    # Get class labels now so that they are invariant across different configurations
    class_labels = metadata['tumor'].unique().tolist()
    
    metadata = _configure(metadata, config)

    # Using Dataset.from_generator here so that the Dataset is cached to disk. We could use Dataset.from_pandas, but 
    # then the dataset would reside in memory.
    def generator():
        for _, row in metadata.iterrows():
            yield row.to_dict()
    dataset = Dataset.from_generator(generator)
    
    if not config.get('unlabeled', False):
        dataset = dataset.cast_column('label', ClassLabel(names=class_labels))

    return dataset.cast_column('image', Image())