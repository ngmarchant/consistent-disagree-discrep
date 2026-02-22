import pandas as pd
from datasets import Dataset, Image, ClassLabel
from pathlib import Path
import os
from .util import _download_and_extract

from typing import Any

URL = "https://worksheets.codalab.org/rest/bundles/0x6313da2b204647e79a14b468131fcd64/contents/blob/"


def _load_metadata(path: str | Path) -> pd.DataFrame:
    
    path = Path(path)
    usecols = ['location_remapped', 'sequence_remapped', 'datetime', 'split', 'filename', 'y']
    metadata = pd.read_csv(path, usecols=usecols, parse_dates=['datetime'], date_format="%Y-%m-%d %H:%M:%S.%f")
    metadata['filename'] = str(path.parent / 'train') + os.sep + metadata['filename']

    return metadata


def _configure(metadata: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:

    # Rename to 'image' and 'label' as is the convention for the Datasets library
    metadata.rename(columns={'filename': 'image', 'y': 'label'}, inplace=True)

    split = config.get('split', None)
    if split is not None:
        mask = (metadata['split'] == split)
        metadata = metadata.loc[mask, :]

    if config.get('remove_metadata', False):
        # Keep only image and label
        metadata = metadata[['image', 'label']]

    if config.get('unlabeled', False):
        # Remove label
        metadata.drop(columns='label', inplace=True)

    return metadata
    

def load_iwildcam(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None, 
    timeout: int | None = None,
    **kwargs
) -> Dataset:
    """Load the WILDS iWildCam 2020 dataset.
    
    Args:
        config: Dictionary with the following optional keys:
            'split': A string specifying which split to load. Valid values are 'train', 'test', 'val', 'id_val', 
                'id_test'. If not present, all splits are loaded.
            'remove_metadata': A boolean. If True, all features except 'image' and 'label' are dropped. Otherwise 
                the additional features are not removed.
            'unlabeled': A boolean. If True, the 'label' feature is dropped. Otherwise the 'label' is not removed.
        cache_dir: 
        timeout: Time allowed for the download to complete in seconds. A value of zero or None disables the timeout.
    
    Returns:
        datasets.Dataset: The loaded dataset
    """
    if config is None:
        config = {}
    files = _download_and_extract("wilds/iwildcam2020_v2", URL, cache_dir=cache_dir, timeout=timeout)
    
    metadata_path = Path(files) / 'metadata.csv' # type: ignore
    metadata = _load_metadata(metadata_path)
    
    # Get class labels now so that they are invariant across different configurations
    class_labels: list[str] = metadata['y'].unique().tolist() # type: ignore

    metadata = _configure(metadata, config)
    
    # Using Dataset.from_generator here so that the Dataset is cached to disk. We could use Dataset.from_pandas, but 
    # then the dataset would reside in memory.
    def generator():
        for _, row in metadata.iterrows():
            yield row.to_dict()
    dataset = Dataset.from_generator(generator)
    
    if not config.get('unlabeled', False):
        dataset = dataset.cast_column('label', ClassLabel(names=class_labels)) # type: ignore
    
    return dataset.cast_column('image', Image()) # type: ignore