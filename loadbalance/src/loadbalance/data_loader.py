"""Data loading and preprocessing utilities"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataLoader:
    """Handles loading and preprocessing of CSV data for neural network training"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.scaler = StandardScaler()
        
    def load_csv(self, filename: str) -> pd.DataFrame:
        """Load a single CSV file"""
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"CSV file not found: {filepath}")
        return pd.read_csv(filepath)
    
    def load_multiple_csvs(self, filenames: List[str]) -> pd.DataFrame:
        """Load and concatenate multiple CSV files"""
        dataframes = [self.load_csv(filename) for filename in filenames]
        return pd.concat(dataframes, ignore_index=True)
    
    def preprocess_data(
        self,
        df: pd.DataFrame,
        target_column: str,
        drop_columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Separate features and target, drop unnecessary columns"""
        df = df.copy()
        
        if drop_columns:
            df = df.drop(columns=drop_columns, errors='ignore')
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataframe")
        
        y = df[target_column]
        X = df.drop(columns=[target_column])
        
        return X, y
    
    def prepare_training_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        normalize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train/val/test sets and optionally normalize"""
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Second split: separate validation from training
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state
        )
        
        # Convert to numpy arrays
        X_train = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
        X_val = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
        X_test = X_test.values if isinstance(X_test, pd.DataFrame) else X_test
        y_train = y_train.values if isinstance(y_train, pd.Series) else y_train
        y_val = y_val.values if isinstance(y_val, pd.Series) else y_val
        y_test = y_test.values if isinstance(y_test, pd.Series) else y_test
        
        # Normalize features if requested
        if normalize:
            X_train = self.scaler.fit_transform(X_train)
            X_val = self.scaler.transform(X_val)
            X_test = self.scaler.transform(X_test)
        
        return X_train, X_val, X_test, y_train, y_val, y_test
