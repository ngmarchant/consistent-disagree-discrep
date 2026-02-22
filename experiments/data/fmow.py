import pandas as pd
from datasets import Dataset, Image, ClassLabel
from pathlib import Path
from .util import _download_and_extract

from typing import Any

URL = "https://worksheets.codalab.org/rest/bundles/0xaec91eb7c9d548ebb15e1b5e60f966ab/contents/blob/"


def _load_metadata(path: str | Path) -> pd.DataFrame:
    
    path = Path(path)
    usecols = ['split', 'spatial_reference', 'epsg', 'category', 'visible', 'country_code', 'cloud_cover', 'timestamp', 'lat', 'lon']
    metadata = pd.read_csv(path, usecols=usecols, parse_dates=['timestamp'], date_format='ISO8601')
    country_code = pd.read_csv(path.parent / 'country_code_mapping.csv', usecols=['alpha-3', 'region'])
    metadata = pd.merge(metadata, country_code, how='left', left_on='country_code', right_on='alpha-3')
    metadata.loc[:, 'region'] = metadata['region'].fillna('Other')
    metadata.drop(columns='alpha-3', inplace=True)

    idx = metadata.index.to_series().astype(str)
    metadata.loc[:, 'image'] = str(path.parent) + '/images/rgb_img_' + idx + '.png'

    return metadata


def _configure(metadata: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:

    # Rename 'category' to 'label' as this is the convention for the Datasets library
    metadata.rename(columns={'category': 'label'}, inplace=True)

    # Make a year column
    metadata.loc[:, 'year'] = metadata['timestamp'].dt.strftime('%Y').astype(int)

    # Filter out sequestered images from full dataset
    mask = metadata['split'] != 'seq'

    years = config.get('years', None)
    if years is not None:
        mask = mask & metadata['year'].isin(years)
    split = config.get('split', None)
    if split is not None:
        mask = mask & (metadata['split'] == split)
    metadata = metadata.loc[mask, :].copy()

    if config.get('remove_metadata', False):
        # Keep only image and label
        metadata = metadata[['image', 'label']]

    if config.get('unlabeled', False):
        # Remove label
        metadata.drop(columns='label', inplace=True)

    return metadata
    

def load_fmow(
    config: dict[str, Any] | None = None,
    cache_dir: str | None = None, 
    timeout: int | None = None,
    **kwargs
) -> Dataset:
    """Load the Functional Map of the World land use / building classification dataset.
    
    Args:
        config: Dictionary with the following optional keys:
            'years': A set of integers specifying which years to load. The centers are identified by 
                integers in the set {2002, ..., 2018}. If not present, all years are loaded.
            'split': A string specifying which split to load. Valid values are 'train', 'test' or 'val'. If not 
                present, all splits are loaded.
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
    files = _download_and_extract("wilds/fmow_v1.1", URL, cache_dir=cache_dir, timeout=timeout)
    
    metadata_path = Path(files) / 'rgb_metadata.csv' # type: ignore
    metadata = _load_metadata(metadata_path)
    
    # Get class labels now so that they are invariant across different configurations
    class_labels = metadata['category'].unique().tolist()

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