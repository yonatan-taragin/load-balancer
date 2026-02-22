"""Configuration settings for the neural network training"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration"""
    data_dir: str = "data"
    csv_files: List[str] = None
    target_column: str = "target"
    drop_columns: Optional[List[str]] = None
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    normalize: bool = True


@dataclass
class ModelConfig:
    """Neural network model configuration"""
    hidden_layers: List[int] = None
    activation: str = "relu"
    output_units: int = 1
    output_activation: str = "sigmoid"
    dropout_rate: float = 0.2
    optimizer: str = "adam"
    loss: str = "binary_crossentropy"
    metrics: List[str] = None
    
    def __post_init__(self):
        if self.hidden_layers is None:
            self.hidden_layers = [64, 32, 16]
        if self.metrics is None:
            self.metrics = ["accuracy"]


@dataclass
class TrainingConfig:
    """Training process configuration"""
    epochs: int = 100
    batch_size: int = 32
    early_stopping_patience: int = 10
    reduce_lr_patience: int = 5
    verbose: int = 1


@dataclass
class PathConfig:
    """Directory paths configuration"""
    data_dir: str = "data"
    model_dir: str = "models"
    log_dir: str = "logs"
