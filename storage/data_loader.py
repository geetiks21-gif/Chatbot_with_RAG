"""
============================================================
AI Agent MVP - Data Loader
============================================================
Utilities for loading and processing various data formats
============================================================
"""

import os
import json
import csv
import logging
from typing import Optional, Dict, Any, List, Union, Callable
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class LoadedData:
    """Container for loaded data with metadata"""
    data: Any
    source: str
    format: str
    loaded_at: datetime
    record_count: int
    metadata: Dict[str, Any]


class DataLoader:
    """
    Universal Data Loader
    
    Supports:
    - JSON, CSV, TXT files
    - Directory loading
    - Data transformation
    - Caching
    
    Usage:
        loader = DataLoader(config)
        data = loader.load_json("data/file.json")
        all_data = loader.load_directory("data/", pattern="*.json")
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Data Loader
        
        Args:
            config: Configuration with:
                - data_path: Base path for data files
                - cache_enabled: Enable caching
                - default_encoding: File encoding
        """
        config = config or {}
        self.data_path = config.get("data_path", "./data")
        self.cache_enabled = config.get("cache_enabled", True)
        self.default_encoding = config.get("default_encoding", "utf-8")
        
        # Cache
        self._cache: Dict[str, LoadedData] = {}
        
        # Custom loaders
        self._custom_loaders: Dict[str, Callable] = {}
        
        logger.info(f"Initialized DataLoader with base path: {self.data_path}")
    
    def _resolve_path(self, path: str) -> Path:
        """Resolve path relative to data_path"""
        p = Path(path)
        if p.is_absolute():
            return p
        return Path(self.data_path) / path
    
    def load_json(
        self,
        path: str,
        use_cache: bool = True
    ) -> LoadedData:
        """
        Load JSON file
        
        Args:
            path: File path
            use_cache: Use cached data if available
            
        Returns:
            LoadedData object
        """
        full_path = self._resolve_path(path)
        cache_key = f"json:{full_path}"
        
        if use_cache and self.cache_enabled and cache_key in self._cache:
            logger.debug(f"Cache hit: {path}")
            return self._cache[cache_key]
        
        with open(full_path, 'r', encoding=self.default_encoding) as f:
            data = json.load(f)
        
        # Count records
        if isinstance(data, list):
            record_count = len(data)
        elif isinstance(data, dict):
            record_count = len(data)
        else:
            record_count = 1
        
        loaded = LoadedData(
            data=data,
            source=str(full_path),
            format="json",
            loaded_at=datetime.now(),
            record_count=record_count,
            metadata={"file_size": full_path.stat().st_size}
        )
        
        if self.cache_enabled:
            self._cache[cache_key] = loaded
        
        logger.info(f"Loaded JSON: {path} ({record_count} records)")
        return loaded
    
    def load_csv(
        self,
        path: str,
        delimiter: str = ",",
        has_header: bool = True,
        use_cache: bool = True
    ) -> LoadedData:
        """
        Load CSV file
        
        Args:
            path: File path
            delimiter: CSV delimiter
            has_header: First row is header
            use_cache: Use cached data if available
            
        Returns:
            LoadedData object with list of dicts (if header) or list of lists
        """
        full_path = self._resolve_path(path)
        cache_key = f"csv:{full_path}"
        
        if use_cache and self.cache_enabled and cache_key in self._cache:
            logger.debug(f"Cache hit: {path}")
            return self._cache[cache_key]
        
        data = []
        with open(full_path, 'r', encoding=self.default_encoding, newline='') as f:
            if has_header:
                reader = csv.DictReader(f, delimiter=delimiter)
                data = list(reader)
            else:
                reader = csv.reader(f, delimiter=delimiter)
                data = list(reader)
        
        loaded = LoadedData(
            data=data,
            source=str(full_path),
            format="csv",
            loaded_at=datetime.now(),
            record_count=len(data),
            metadata={
                "file_size": full_path.stat().st_size,
                "has_header": has_header,
                "delimiter": delimiter
            }
        )
        
        if self.cache_enabled:
            self._cache[cache_key] = loaded
        
        logger.info(f"Loaded CSV: {path} ({len(data)} records)")
        return loaded
    
    def load_text(
        self,
        path: str,
        use_cache: bool = True
    ) -> LoadedData:
        """
        Load text file
        
        Args:
            path: File path
            use_cache: Use cached data if available
            
        Returns:
            LoadedData object with text content
        """
        full_path = self._resolve_path(path)
        cache_key = f"text:{full_path}"
        
        if use_cache and self.cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]
        
        with open(full_path, 'r', encoding=self.default_encoding) as f:
            text = f.read()
        
        loaded = LoadedData(
            data=text,
            source=str(full_path),
            format="text",
            loaded_at=datetime.now(),
            record_count=len(text.split('\n')),
            metadata={"file_size": full_path.stat().st_size}
        )
        
        if self.cache_enabled:
            self._cache[cache_key] = loaded
        
        logger.info(f"Loaded text: {path}")
        return loaded
    
    def load_file(
        self,
        path: str,
        use_cache: bool = True
    ) -> LoadedData:
        """
        Auto-detect and load file based on extension
        
        Args:
            path: File path
            use_cache: Use cached data if available
            
        Returns:
            LoadedData object
        """
        full_path = self._resolve_path(path)
        ext = full_path.suffix.lower()
        
        # Check custom loaders
        if ext in self._custom_loaders:
            return self._custom_loaders[ext](path, use_cache)
        
        # Built-in loaders
        if ext == ".json":
            return self.load_json(path, use_cache)
        elif ext == ".csv":
            return self.load_csv(path, use_cache=use_cache)
        elif ext in [".txt", ".md", ".log"]:
            return self.load_text(path, use_cache)
        else:
            # Default to text
            return self.load_text(path, use_cache)
    
    def load_directory(
        self,
        directory: str,
        pattern: str = "*",
        recursive: bool = True,
        use_cache: bool = True
    ) -> List[LoadedData]:
        """
        Load all matching files from directory
        
        Args:
            directory: Directory path
            pattern: Glob pattern (e.g., "*.json")
            recursive: Search subdirectories
            use_cache: Use cached data if available
            
        Returns:
            List of LoadedData objects
        """
        dir_path = self._resolve_path(directory)
        
        if recursive:
            files = list(dir_path.rglob(pattern))
        else:
            files = list(dir_path.glob(pattern))
        
        loaded_files = []
        for file in files:
            if file.is_file():
                try:
                    loaded = self.load_file(str(file), use_cache)
                    loaded_files.append(loaded)
                except Exception as e:
                    logger.error(f"Failed to load {file}: {e}")
        
        logger.info(f"Loaded {len(loaded_files)} files from {directory}")
        return loaded_files
    
    def register_loader(
        self,
        extension: str,
        loader: Callable[[str, bool], LoadedData]
    ):
        """
        Register custom file loader
        
        Args:
            extension: File extension (e.g., ".xml")
            loader: Loader function(path, use_cache) -> LoadedData
        """
        self._custom_loaders[extension.lower()] = loader
    
    def transform_data(
        self,
        loaded: LoadedData,
        transformer: Callable[[Any], Any]
    ) -> LoadedData:
        """
        Transform loaded data
        
        Args:
            loaded: LoadedData to transform
            transformer: Function to apply to data
            
        Returns:
            New LoadedData with transformed content
        """
        transformed = transformer(loaded.data)
        
        # Count records in transformed data
        if isinstance(transformed, list):
            record_count = len(transformed)
        elif isinstance(transformed, dict):
            record_count = len(transformed)
        else:
            record_count = loaded.record_count
        
        return LoadedData(
            data=transformed,
            source=loaded.source,
            format=loaded.format,
            loaded_at=datetime.now(),
            record_count=record_count,
            metadata={**loaded.metadata, "transformed": True}
        )
    
    def save_json(
        self,
        data: Any,
        path: str,
        indent: int = 2
    ) -> bool:
        """
        Save data as JSON
        
        Args:
            data: Data to save
            path: Output path
            indent: JSON indentation
            
        Returns:
            True if successful
        """
        try:
            full_path = self._resolve_path(path)
            full_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(full_path, 'w', encoding=self.default_encoding) as f:
                json.dump(data, f, indent=indent, ensure_ascii=False, default=str)
            
            logger.info(f"Saved JSON: {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save JSON {path}: {e}")
            return False
    
    def save_csv(
        self,
        data: List[Dict],
        path: str,
        fieldnames: Optional[List[str]] = None
    ) -> bool:
        """
        Save data as CSV
        
        Args:
            data: List of dicts to save
            path: Output path
            fieldnames: CSV column names
            
        Returns:
            True if successful
        """
        try:
            full_path = self._resolve_path(path)
            full_path.parent.mkdir(parents=True, exist_ok=True)
            
            if not fieldnames and data:
                fieldnames = list(data[0].keys())
            
            with open(full_path, 'w', encoding=self.default_encoding, newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data)
            
            logger.info(f"Saved CSV: {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save CSV {path}: {e}")
            return False
    
    def clear_cache(self, pattern: Optional[str] = None):
        """
        Clear data cache
        
        Args:
            pattern: Only clear cache keys matching pattern
        """
        if pattern:
            keys_to_remove = [k for k in self._cache if pattern in k]
            for key in keys_to_remove:
                del self._cache[key]
            logger.info(f"Cleared {len(keys_to_remove)} cache entries matching '{pattern}'")
        else:
            count = len(self._cache)
            self._cache.clear()
            logger.info(f"Cleared all {count} cache entries")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "entries": len(self._cache),
            "keys": list(self._cache.keys()),
            "total_records": sum(d.record_count for d in self._cache.values())
        }


# ============================================================
# Data Processing Utilities
# ============================================================

def flatten_json(
    data: Dict,
    separator: str = ".",
    parent_key: str = ""
) -> Dict[str, Any]:
    """
    Flatten nested JSON to single level
    
    Args:
        data: Nested dictionary
        separator: Key separator
        parent_key: Prefix for keys
        
    Returns:
        Flattened dictionary
    """
    items = []
    for key, value in data.items():
        new_key = f"{parent_key}{separator}{key}" if parent_key else key
        
        if isinstance(value, dict):
            items.extend(flatten_json(value, separator, new_key).items())
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, dict):
                    items.extend(flatten_json(item, separator, f"{new_key}[{i}]").items())
                else:
                    items.append((f"{new_key}[{i}]", item))
        else:
            items.append((new_key, value))
    
    return dict(items)


def extract_text_from_data(
    data: Union[Dict, List, str],
    text_fields: Optional[List[str]] = None
) -> str:
    """
    Extract text content from structured data for embedding
    
    Args:
        data: Data to extract text from
        text_fields: Specific fields to extract (optional)
        
    Returns:
        Combined text string
    """
    texts = []
    
    def extract(obj, path=""):
        if isinstance(obj, str):
            if text_fields is None or path in text_fields:
                texts.append(obj)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                new_path = f"{path}.{key}" if path else key
                extract(value, new_path)
        elif isinstance(obj, list):
            for item in obj:
                extract(item, path)
    
    extract(data)
    return "\n\n".join(texts)


def filter_data(
    data: List[Dict],
    filters: Dict[str, Any]
) -> List[Dict]:
    """
    Filter list of dicts by field values
    
    Args:
        data: List of dicts
        filters: Field-value pairs to filter by
        
    Returns:
        Filtered list
    """
    result = []
    for item in data:
        match = True
        for key, value in filters.items():
            if key not in item or item[key] != value:
                match = False
                break
        if match:
            result.append(item)
    return result


def aggregate_data(
    data: List[Dict],
    group_by: str,
    aggregations: Dict[str, str]
) -> List[Dict]:
    """
    Aggregate data by field
    
    Args:
        data: List of dicts
        group_by: Field to group by
        aggregations: Field -> aggregation type (sum, count, avg, min, max)
        
    Returns:
        Aggregated data
    """
    from collections import defaultdict
    
    groups = defaultdict(list)
    for item in data:
        key = item.get(group_by)
        groups[key].append(item)
    
    result = []
    for key, items in groups.items():
        row = {group_by: key}
        
        for field, agg_type in aggregations.items():
            values = [item.get(field, 0) for item in items if field in item]
            
            if agg_type == "sum":
                row[f"{field}_sum"] = sum(values)
            elif agg_type == "count":
                row[f"{field}_count"] = len(values)
            elif agg_type == "avg":
                row[f"{field}_avg"] = sum(values) / len(values) if values else 0
            elif agg_type == "min":
                row[f"{field}_min"] = min(values) if values else None
            elif agg_type == "max":
                row[f"{field}_max"] = max(values) if values else None
        
        result.append(row)
    
    return result
