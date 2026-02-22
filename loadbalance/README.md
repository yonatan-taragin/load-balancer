# Load Balance Neural Network Trainer

A Python project for training neural networks on CSV data using TensorFlow and Keras.

## Project Structure

```
loadbalance/
├── src/
│   └── loadbalance/
│       ├── __init__.py          # Package initialization
│       ├── data_loader.py       # CSV data loading and preprocessing
│       ├── model.py             # Neural network model definition
│       ├── visualizer.py        # Training visualization utilities
│       └── config.py            # Configuration dataclasses
├── data/                        # Directory for CSV files
│   └── sample_data.csv          # Example dataset
├── models/                      # Saved model files
├── logs/                        # Training logs and plots
├── main.py                      # Main training script
├── pyproject.toml              # Project dependencies
└── uv.lock                     # Locked dependencies

```

## Setup

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

1. Install dependencies (already done):
   ```bash
   uv sync
   ```

2. Activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```

## Usage

### Basic Training

1. Place your CSV files in the `data/` directory
2. Edit `main.py` to configure:
   - `csv_files`: List of CSV filenames to load
   - `target_column`: Name of the target/label column
   - `drop_columns`: Columns to exclude from training
   - Model architecture and training parameters

3. Run the training script:
   ```bash
   uv run python main.py
   ```

### Configuration

Edit the configuration in `main.py`:

```python
# Data configuration
data_config = DataConfig(
    csv_files=["data.csv"],
    target_column="target",
    test_size=0.2,
    val_size=0.1,
    normalize=True
)

# Model configuration
model_config = ModelConfig(
    hidden_layers=[64, 32, 16],
    activation="relu",
    output_units=1,
    output_activation="sigmoid",  # 'linear' for regression, 'softmax' for multiclass
    dropout_rate=0.2,
    loss="binary_crossentropy",   # 'mse' for regression
    metrics=["accuracy"]
)

# Training configuration
training_config = TrainingConfig(
    epochs=100,
    batch_size=32,
    early_stopping_patience=10
)
```

## Features

- **Data Loading**: Load single or multiple CSV files
- **Preprocessing**: Automatic train/validation/test splitting and normalization
- **Model Building**: Configurable feedforward neural networks
- **Training**: Includes early stopping, learning rate reduction, and model checkpointing
- **Visualization**: Automatic plotting of training history and results
- **Model Persistence**: Save and load trained models

## Output

After training:
- Best model: `models/best_model.keras`
- Final model: `models/final_model.keras`
- Training plots: `logs/training_history.png`
- Prediction plots: `logs/predictions_vs_actual.png` (for regression)

## Dependencies

- TensorFlow 2.20+
- Keras 3.13+
- Pandas 2.3+
- NumPy 2.4+
- Scikit-learn 1.8+
- Matplotlib 3.10+
