"""Main training script for neural network model"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from loadbalance.data_loader import DataLoader
from loadbalance.model import NeuralNetworkModel
from loadbalance.visualizer import TrainingVisualizer
from loadbalance.config import DataConfig, ModelConfig, TrainingConfig, PathConfig


def main():
    """Main training pipeline"""
    
    # Configuration
    data_config = DataConfig(
        data_dir="data",
        csv_files=["sample_data.csv"],  # Update with your CSV files
        target_column="target",   # Update with your target column name
        drop_columns=None,        # Add columns to drop if needed
        test_size=0.2,
        val_size=0.1,
        normalize=True
    )
    
    model_config = ModelConfig(
        hidden_layers=[64, 32, 16],
        activation="relu",
        output_units=1,
        output_activation="sigmoid",  # Use 'linear' for regression, 'softmax' for multiclass
        dropout_rate=0.2,
        optimizer="adam",
        loss="binary_crossentropy",  # Use 'mse' for regression, 'categorical_crossentropy' for multiclass
        metrics=["accuracy"]
    )
    
    training_config = TrainingConfig(
        epochs=100,
        batch_size=32,
        early_stopping_patience=10,
        reduce_lr_patience=5,
        verbose=1
    )
    
    path_config = PathConfig(
        data_dir="data",
        model_dir="models",
        log_dir="logs"
    )
    
    print("=" * 70)
    print("NEURAL NETWORK TRAINING PIPELINE")
    print("=" * 70)
    
    # Step 1: Load and preprocess data
    print("\n[1/5] Loading data...")
    data_loader = DataLoader(data_dir=path_config.data_dir)
    
    try:
        # Load CSV files
        if len(data_config.csv_files) == 1:
            df = data_loader.load_csv(data_config.csv_files[0])
        else:
            df = data_loader.load_multiple_csvs(data_config.csv_files)
        
        print(f"  Loaded {len(df)} rows")
        print(f"  Columns: {list(df.columns)}")
        
        # Preprocess data
        X, y = data_loader.preprocess_data(
            df,
            target_column=data_config.target_column,
            drop_columns=data_config.drop_columns
        )
        
        print(f"  Features shape: {X.shape}")
        print(f"  Target shape: {y.shape}")
        
    except FileNotFoundError as e:
        print(f"\n  ERROR: {e}")
        print(f"  Please ensure CSV files exist in the '{path_config.data_dir}' directory")
        print(f"  Example: Create a sample CSV file or update csv_files in the configuration")
        return
    
    # Step 2: Prepare training data
    print("\n[2/5] Preparing training data...")
    X_train, X_val, X_test, y_train, y_val, y_test = data_loader.prepare_training_data(
        X, y,
        test_size=data_config.test_size,
        val_size=data_config.val_size,
        random_state=data_config.random_state,
        normalize=data_config.normalize
    )
    
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Validation set: {X_val.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    
    # Step 3: Build and compile model
    print("\n[3/5] Building model...")
    nn_model = NeuralNetworkModel(
        input_shape=X_train.shape[1],
        model_dir=path_config.model_dir
    )
    
    nn_model.build_model(
        hidden_layers=model_config.hidden_layers,
        activation=model_config.activation,
        output_units=model_config.output_units,
        output_activation=model_config.output_activation,
        dropout_rate=model_config.dropout_rate
    )
    
    nn_model.compile_model(
        optimizer=model_config.optimizer,
        loss=model_config.loss,
        metrics=model_config.metrics
    )
    
    print("\nModel Architecture:")
    nn_model.get_model_summary()
    
    # Step 4: Train model
    print("\n[4/5] Training model...")
    history = nn_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=training_config.epochs,
        batch_size=training_config.batch_size,
        early_stopping_patience=training_config.early_stopping_patience,
        reduce_lr_patience=training_config.reduce_lr_patience,
        verbose=training_config.verbose
    )
    
    # Step 5: Evaluate and visualize
    print("\n[5/5] Evaluating model...")
    test_results = nn_model.evaluate(X_test, y_test)
    
    print(f"\nTest Results:")
    for metric_name, value in zip(['loss'] + model_config.metrics, test_results):
        print(f"  {metric_name}: {value:.4f}")
    
    # Save model
    nn_model.save_model("final_model.keras")
    
    # Visualize results
    print("\nGenerating visualizations...")
    visualizer = TrainingVisualizer(output_dir=path_config.log_dir)
    visualizer.plot_training_history(history)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
