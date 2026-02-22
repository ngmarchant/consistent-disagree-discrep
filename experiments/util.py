import importlib
from pathlib import Path
import json
import fcntl
import os
from datetime import datetime
from dataclasses import asdict, is_dataclass
from typing import Any
from types import ModuleType


def load_config_module(config_path: str | Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("config", str(config_path))
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    return config_module


def dump_to_json(data: dict[Any, Any], path: str | Path):
    with open(str(path), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


class ExperimentLogger:
    """A context manager logger for experimental results that writes each result immediately to disk as part of a 
    JSON array
    """
    
    def __init__(
        self, 
        log_file: str | Path, 
        overwrite: bool = False,
        indent: int | None = 2
    ) -> None:
        """
        Initialize the experiment logger.
        
        Args:
            log_file: Path to the JSON log file
            overwrite: If True, overwrite existing file. If False, raise error if file exists.
            indent: JSON indentation level (None for compact format)
        """
        self.log_file = Path(log_file)
        self.overwrite = overwrite
        self.indent = indent
        self.file_handle = None
        self.first_entry = True
        
        # Ensure parent directory exists
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
    
    def __enter__(self):
        """Enter context manager and initialize the JSON array."""
        if self.log_file.exists():
            if not self.overwrite:
                raise FileExistsError(f"Log file {self.log_file} already exists. "
                                       "Set overwrite=True to overwrite.")
        
        self.file_handle = open(self.log_file, 'w', newline='\n')
        fcntl.flock(self.file_handle.fileno(), fcntl.LOCK_EX)
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager and finalize the JSON array."""
        if self.file_handle:
            # Close JSON array
            if not self.first_entry:
                close_array = '\n]' if self.indent else ']'
                self.file_handle.write(close_array)
            self.file_handle.flush()
            os.fsync(self.file_handle.fileno())
            self.file_handle.close()
            self.file_handle = None
    
    def _json_serializer(self, obj):
        """Custom JSON serializer for common ML objects."""
        if hasattr(obj, 'tolist'):  # numpy arrays, torch tensors
            return obj.tolist()
        elif hasattr(obj, 'item'):  # scalar tensors
            return obj.item()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        elif is_dataclass(obj):
            return asdict(obj)
        else:
            return str(obj)
    
    def log(self, result: dict[str, Any]) -> None:
        """
        Log a single experimental result.
        
        Args:
            result: Dictionary containing experimental results
        """
        if not self.file_handle:
            raise RuntimeError("Logger must be used as a context manager")
        
        # Add timestamp to result
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            **result
        }

        if self.first_entry:
            open_array = '[\n' if self.indent else '['
            self.file_handle.write(open_array)
        else:
            entry_separator = ',\n' if self.indent else ','
            self.file_handle.write(entry_separator)
        
        # Write the JSON entry
        entry_json = json.dumps(log_entry, indent=self.indent, default=self._json_serializer)
        if self.indent is not None:
            # Add base indentation to each line to fit within the array structure
            base_indent = ' ' * self.indent
            entry_json = base_indent + entry_json.replace('\n', '\n' + base_indent)
        self.file_handle.write(entry_json)
        
        self.file_handle.flush()
        os.fsync(self.file_handle.fileno())  # Force write to disk
        
        self.first_entry = False