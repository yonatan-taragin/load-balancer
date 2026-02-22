"""Visualization utilities for training metrics and results"""

import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


class TrainingVisualizer:
    """Visualize training history and model performance"""
    
    def __init__(self, output_dir: str = "logs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def plot_training_history(self, history, save: bool = True):
        """Plot training and validation loss/accuracy"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot loss
        axes[0].plot(history.history['loss'], label='Training Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Model Loss Over Epochs')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot accuracy (if available)
        if 'accuracy' in history.history:
            axes[1].plot(history.history['accuracy'], label='Training Accuracy')
            axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Accuracy')
            axes[1].set_title('Model Accuracy Over Epochs')
            axes[1].legend()
            axes[1].grid(True)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / "training_history.png"
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {filepath}")
        
        plt.show()
        return fig
    
    def plot_predictions_vs_actual(self, y_true, y_pred, save: bool = True):
        """Plot predicted vs actual values (for regression)"""
        plt.figure(figsize=(8, 8))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Predictions vs Actual Values')
        plt.grid(True)
        
        if save:
            filepath = self.output_dir / "predictions_vs_actual.png"
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Predictions plot saved to {filepath}")
        
        plt.show()
    
    def plot_residuals(self, y_true, y_pred, save: bool = True):
        """Plot residuals for regression analysis"""
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals scatter plot
        axes[0].scatter(y_pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residual Plot')
        axes[0].grid(True)
        
        # Residuals histogram
        axes[1].hist(residuals, bins=50, edgecolor='black')
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Residual Distribution')
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / "residuals.png"
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Residuals plot saved to {filepath}")
        
        plt.show()
        return fig
