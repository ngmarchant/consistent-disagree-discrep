from datasets.download import DownloadManager, DownloadConfig
from pathlib import Path
import aiohttp

from typing import Any


def _download_and_extract(
    dataset_name: str, 
    url_or_urls: str | list[str] | dict[Any, str], 
    cache_dir: str | Path | None = None, 
    timeout: int | None = None
):
    """Download and extract URLs
    
    Args:
        dataset_name: 
        url_or_urls: URL or `list` or `dict` of URLs to download. Each URL is a `str`.
        cache_dir: Specify a cache directory to save the file to (overwrite the
            default cache dir).
        timeout: Time allowed for the download to complete in seconds. A value of zero or None disables the timeout.
    
    Returns:
        Paths to the extracted dataset directories
    """
    download_config = DownloadConfig(
        cache_dir=cache_dir, 
        use_etag=False,
        storage_options={'client_kwargs': {'timeout': aiohttp.ClientTimeout(total=timeout)}}
    )
    dl_manager = DownloadManager(dataset_name=dataset_name, download_config=download_config)
    return dl_manager.download_and_extract(url_or_urls)


def download(
    dataset_name: str, 
    url_or_urls: str | list[str] | dict[Any, str], 
    cache_dir: str | None = None, 
    timeout: int | None = None
):
    """Download URLs
    
    Args:
        dataset_name: 
        url_or_urls: URL or `list` or `dict` of URLs to download. Each URL is a `str`.
        cache_dir: Specify a cache directory to save the file to (overwrite the
            default cache dir).
        timeout: Time allowed for the download to complete in seconds. A value of zero or None disables the timeout.
    
    Returns:
        Paths to downloaded files
    """
    download_config = DownloadConfig(
        cache_dir=cache_dir, 
        storage_options={'client_kwargs': {'timeout': aiohttp.ClientTimeout(total=timeout)}}
    )
    dl_manager = DownloadManager(dataset_name=dataset_name, download_config=download_config)
    return dl_manager.download(url_or_urls)
