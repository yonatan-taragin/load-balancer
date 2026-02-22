"""ZVM log data loading utilities"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class ZVMDataLoader:
    """Handles loading and preprocessing of ZVM CSV log files"""
    
    # Default column definitions for each CSV file type
    # Each definition contains 'columns' (source column names) and 'display_names' (names for output CSV)
    DEFAULT_COLUMN_DEFINITIONS = {
        'cpu_usage': {
            'columns': ['cpu_usage'],
            'display_names': ['cpu_usage']
        },
        'memory_pool': {
            'columns': ['used_gross', 'used_net', 'free'],
            'display_names': ['memory_used_gross', 'memory_used_net', 'memory_free']
        },
        'local_mmi': {
            'columns': ['limit', 'used'],
            'display_names': ['local_mmi_limit', 'local_mmi_used']
        },
        'psrs_mmi': {
            'columns': ['limit', 'used'],
            'display_names': ['psrs_mmi_limit', 'psrs_mmi_used']
        },
        'net_sent_bytes': {
            'columns': ['bandwidth', 'total_count_delta'],
            'display_names': ['net_bandwidth', 'net_sent_delta']
        },
    }
    
    def __init__(self, base_dir: str = "zvm", column_definitions: Optional[Dict[str, List[str]]] = None):
        """
        Initialize the ZVM data loader
        
        Args:
            base_dir: Base directory containing ZVM data folders (e.g., 'zvm')
            column_definitions: Optional dict mapping CSV file types to column definitions.
                              Each definition should have 'columns' and 'display_names' keys.
                              If None, uses DEFAULT_COLUMN_DEFINITIONS.
                              Example: {'cpu_usage': {'columns': ['cpu_usage'], 'display_names': ['CPU Usage']}}
        """
        self.base_dir = Path(base_dir)
        self.column_definitions = column_definitions if column_definitions is not None else self.DEFAULT_COLUMN_DEFINITIONS.copy()
        
    def load_csv_feature(
        self, 
        filepath: Path,
        timestamp_col: str = 'timestamp',
        columns: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a single CSV file and extract timestamp and data vectors
        
        Args:
            filepath: Path to the CSV file
            timestamp_col: Name of the timestamp column (default: 'timestamp')
            columns: List of specific columns to load. If None, uses column definitions
                    based on the filename, or all non-ignored columns if no definition exists.
            
        Returns:
            Tuple of (timestamps, data) where:
                - timestamps: numpy array of datetime objects
                - data: numpy array of feature values (2D array with shape [n_samples, n_features])
        """
        if not filepath.exists():
            raise FileNotFoundError(f"CSV file not found: {filepath}")
        
        # Load the CSV file
        df = pd.read_csv(filepath)
        
        # Extract timestamps
        if timestamp_col not in df.columns:
            raise ValueError(f"Timestamp column '{timestamp_col}' not found in {filepath}")
        
        timestamps = pd.to_datetime(df[timestamp_col]).values
        
        # Determine which columns to load
        if columns is None:
            # Try to get column definition based on filename
            feature_name = filepath.stem
            if feature_name in self.column_definitions:
                col_def = self.column_definitions[feature_name]
                # Handle both old list format and new dict format for backwards compatibility
                if isinstance(col_def, dict):
                    data_columns = col_def['columns']
                else:
                    data_columns = col_def
            else:
                # Fallback: load all columns except timestamp and ignored columns
                ignore_cols = ['source_file', 'line_number']
                data_columns = [col for col in df.columns 
                              if col != timestamp_col and col not in ignore_cols]
        else:
            data_columns = columns
        
        # Validate that requested columns exist
        missing_cols = [col for col in data_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in {filepath}: {missing_cols}")
        
        if not data_columns:
            raise ValueError(f"No data columns found in {filepath}")
        
        data = df[data_columns].values
        
        return timestamps, data
    
    def get_column_names(self, feature_name: str) -> Optional[List[str]]:
        """
        Get the source column names for a specific feature
        
        Args:
            feature_name: Name of the feature (CSV file stem)
            
        Returns:
            List of source column names, or None if not defined
        """
        col_def = self.column_definitions.get(feature_name)
        if col_def is None:
            return None
        # Handle both old list format and new dict format
        if isinstance(col_def, dict):
            return col_def['columns']
        else:
            return col_def
    
    def get_display_names(self, feature_name: str) -> Optional[List[str]]:
        """
        Get the display names for a specific feature (used in output CSV)
        
        Args:
            feature_name: Name of the feature (CSV file stem)
            
        Returns:
            List of display names, or None if not defined
        """
        col_def = self.column_definitions.get(feature_name)
        if col_def is None:
            return None
        # Handle both old list format and new dict format
        if isinstance(col_def, dict):
            return col_def.get('display_names', col_def['columns'])
        else:
            return col_def
    
    def load_host_data(
        self, 
        host_dir: str,
        feature_files: Optional[List[str]] = None
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Load all CSV files for a specific host
        
        Args:
            host_dir: Directory name for the host (e.g., '192.168.3.22')
            feature_files: Optional list of specific CSV files to load.
                          If None, loads all CSV files in the directory.
            
        Returns:
            Dictionary mapping feature names to (timestamps, data) tuples
        """
        host_path = self.base_dir / host_dir
        
        if not host_path.exists():
            raise FileNotFoundError(f"Host directory not found: {host_path}")
        
        # Get list of CSV files to load
        if feature_files is None:
            csv_files = list(host_path.glob("*.csv"))
        else:
            csv_files = [host_path / f for f in feature_files]
        
        # Load each CSV file
        features = {}
        for csv_file in csv_files:
            feature_name = csv_file.stem  # filename without extension
            try:
                timestamps, data = self.load_csv_feature(csv_file)
                features[feature_name] = (timestamps, data)
            except Exception as e:
                print(f"Warning: Failed to load {csv_file}: {e}")
        
        return features
    
    def load_all_hosts(
        self,
        host_dirs: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """
        Load data for multiple hosts
        
        Args:
            host_dirs: List of host directory names. If None, loads all subdirectories.
            
        Returns:
            Dictionary mapping host names to their feature dictionaries
        """
        if host_dirs is None:
            # Find all subdirectories in base_dir
            host_dirs = [d.name for d in self.base_dir.iterdir() 
                        if d.is_dir() and not d.name.startswith('.')]
        
        all_data = {}
        for host_dir in host_dirs:
            try:
                all_data[host_dir] = self.load_host_data(host_dir)
            except Exception as e:
                print(f"Warning: Failed to load host {host_dir}: {e}")
        
        return all_data
    
    def get_feature_vector(
        self,
        features_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
        feature_name: str,
        column_index: int = 0
    ) -> np.ndarray:
        """
        Extract a specific feature vector from the features dictionary
        
        Args:
            features_dict: Dictionary returned by load_host_data
            feature_name: Name of the feature (e.g., 'cpu_usage')
            column_index: Index of the data column to extract (default: 0)
            
        Returns:
            1D numpy array containing the feature values
        """
        if feature_name not in features_dict:
            raise KeyError(f"Feature '{feature_name}' not found. Available: {list(features_dict.keys())}")
        
        timestamps, data = features_dict[feature_name]
        
        if data.ndim == 1:
            return data
        elif column_index < data.shape[1]:
            return data[:, column_index]
        else:
            raise IndexError(f"Column index {column_index} out of range for feature '{feature_name}'")
    
    def align_features_by_time(
        self,
        features_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
        round_to_seconds: float = 2.0
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Dict[str, int]]]:
        """
        Align multiple features to common timestamps with configurable rounding
        
        Timestamps are rounded to the nearest interval (default 2 seconds) before alignment.
        This allows for slight variations in timestamp recording across different features.
        Missing values are forward-filled with the previous value.
        
        Args:
            features_dict: Dictionary of features from load_host_data
            round_to_seconds: Round timestamps to nearest N seconds (default: 2.0)
            
        Returns:
            Tuple of (common_timestamps, aligned_features_dict, alignment_stats) where:
                - common_timestamps: numpy array of aligned timestamps (union of all timestamps)
                - aligned_features_dict: maps feature names to aligned data arrays
                - alignment_stats: dict mapping feature names to stats dict with keys:
                    'original': original sample count
                    'after_rounding': samples after deduplication from rounding
                    'aligned': samples in final aligned output
                    'forward_filled': number of samples that were forward-filled
        """
        if not features_dict:
            return np.array([]), {}, {}
        
        # Convert round_to_seconds to nanoseconds for numpy datetime64
        round_to_ns = int(round_to_seconds * 1e9)
        
        def round_timestamps(timestamps: np.ndarray) -> np.ndarray:
            """Round timestamps to nearest interval"""
            # Convert to int64 (nanoseconds since epoch)
            ts_ns = timestamps.astype('datetime64[ns]').astype(np.int64)
            # Round to nearest interval
            rounded_ns = np.round(ts_ns / round_to_ns) * round_to_ns
            # Convert back to datetime64
            return rounded_ns.astype('datetime64[ns]')
        
        # Track alignment statistics
        alignment_stats = {}
        
        # Round all timestamps and create mapping
        rounded_data = {}
        for feature_name, (timestamps, data) in features_dict.items():
            original_count = len(timestamps)
            rounded_ts = round_timestamps(timestamps)
            
            # Handle potential duplicates after rounding by keeping first occurrence
            unique_ts, unique_indices = np.unique(rounded_ts, return_index=True)
            after_rounding_count = len(unique_ts)
            
            rounded_data[feature_name] = (unique_ts, data[unique_indices])
            
            # Initialize stats for this feature
            alignment_stats[feature_name] = {
                'original': original_count,
                'after_rounding': after_rounding_count,
                'aligned': 0,  # Will be updated later
                'forward_filled': 0  # Will be calculated later
            }
        
        # Find union of all timestamps (not intersection)
        all_rounded_timestamps = [ts for ts, _ in rounded_data.values()]
        common_timestamps = all_rounded_timestamps[0]
        
        for timestamps in all_rounded_timestamps[1:]:
            common_timestamps = np.union1d(common_timestamps, timestamps)
        
        # Align each feature to common timestamps using forward fill
        aligned_features = {}
        for feature_name, (rounded_ts, data) in rounded_data.items():
            # Create aligned array with forward fill
            aligned_data = []
            last_value = None
            forward_filled_count = 0
            
            for target_ts in common_timestamps:
                # Check if this timestamp exists in the feature's data
                idx = np.where(rounded_ts == target_ts)[0]
                
                if len(idx) > 0:
                    # Found exact match
                    last_value = data[idx[0]]
                    aligned_data.append(last_value)
                elif last_value is not None:
                    # Forward fill with previous value
                    aligned_data.append(last_value)
                    forward_filled_count += 1
                else:
                    # No previous value available - this timestamp is before first data point
                    # Use zeros or NaN based on data type
                    if data.ndim == 1:
                        aligned_data.append(0)
                    else:
                        aligned_data.append(np.zeros(data.shape[1]))
                    forward_filled_count += 1
            
            # Convert to numpy array
            aligned_features[feature_name] = np.array(aligned_data)
            
            # Update alignment stats
            alignment_stats[feature_name]['aligned'] = len(aligned_features[feature_name])
            alignment_stats[feature_name]['forward_filled'] = forward_filled_count
        
        return common_timestamps, aligned_features, alignment_stats
