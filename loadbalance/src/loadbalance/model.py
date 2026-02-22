"""Neural network model definition and training"""

import tensorflow as tf
from tensorflow import keras
from keras import layers, models, callbacks
from pathlib import Path
from typing import Tuple, Optional, List
import json


class NeuralNetworkModel:
    """Builds and trains neural network models"""
    
    def __init__(self, input_shape: int, model_dir: str = "models"):
        self.input_shape = input_shape
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.model: Optional[keras.Model] = None
        self.history = None
        
    def build_model(
        self,
        hidden_layers: List[int] = [64, 32, 16],
        activation: str = "relu",
        output_units: int = 1,
        output_activation: str = "sigmoid",
        dropout_rate: float = 0.2
    ) -> keras.Model:
        """Build a feedforward neural network"""
        model = models.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=(self.input_shape,)))
        
        # Hidden layers with dropout
        for i, units in enumerate(hidden_layers):
            model.add(layers.Dense(units, activation=activation, name=f"dense_{i+1}"))
            if dropout_rate > 0:
                model.add(layers.Dropout(dropout_rate, name=f"dropout_{i+1}"))
        
        # Output layer
        model.add(layers.Dense(output_units, activation=output_activation, name="output"))
        
        self.model = model
        return model
    
    def compile_model(
        self,
        optimizer: str = "adam",
        loss: str = "binary_crossentropy",
        metrics: List[str] = ["accuracy"]
    ):
        """Compile the model with optimizer, loss, and metrics"""
        if self.model is None:
            raise ValueError("Model must be built before compilation")
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
    
    def train(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs: int = 100,
        batch_size: int = 32,
        early_stopping_patience: int = 10,
        reduce_lr_patience: int = 5,
        verbose: int = 1
    ):
        """Train the model with callbacks"""
        if self.model is None:
            raise ValueError("Model must be built and compiled before training")
        
        # Define callbacks
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / "best_model.keras"),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=verbose
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test) -> Tuple[float, ...]:
        """Evaluate the model on test data"""
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        return results
    
    def save_model(self, filename: str = "final_model.keras"):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        filepath = self.model_dir / filename
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filename: str = "final_model.keras"):
        """Load a saved model"""
        filepath = self.model_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model
    
    def get_model_summary(self):
        """Print model architecture summary"""
        if self.model is None:
            raise ValueError("Model must be built first")
        
        return self.model.summary()
