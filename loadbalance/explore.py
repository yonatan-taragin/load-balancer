"""Explore and visualize the structure of ZVM log data"""

from src.loadbalance.zvm_log_loader import ZVMDataLoader
import numpy as np
import pandas as pd
from pathlib import Path


def print_separator(char='=', length=80):
    """Print a separator line"""
    print(char * length)


def save_aligned_features_to_csv(
    common_timestamps: np.ndarray,
    aligned_features: dict,
    loader: ZVMDataLoader,
    output_file: str
):
    """
    Save aligned features to a CSV file
    
    Args:
        common_timestamps: Array of aligned timestamps
        aligned_features: Dictionary of aligned feature data
        loader: ZVMDataLoader instance to get column definitions
        output_file: Output CSV filename
    """
    # Start with timestamps
    data_dict = {'timestamp': common_timestamps}
    
    # Get display names from the loader's definitions
    for feature_name, feature_data in aligned_features.items():
        display_names = loader.get_display_names(feature_name)
        
        if feature_data.ndim == 1:
            # Single column
            if display_names and len(display_names) == 1:
                column_name = display_names[0]
            else:
                column_name = feature_name
            data_dict[column_name] = feature_data
        else:
            # Multiple columns - use defined display names
            for col_idx in range(feature_data.shape[1]):
                if display_names and col_idx < len(display_names):
                    column_name = display_names[col_idx]
                else:
                    column_name = f"{feature_name}_col{col_idx}"
                data_dict[column_name] = feature_data[:, col_idx]
    
    # Create DataFrame and save
    df = pd.DataFrame(data_dict)
    df.to_csv(output_file, index=False)


def explore_zvm_data():
    """Load and explore ZVM data structure"""
    
    print_separator()
    print("ZVM Data Loader - Data Structure Explorer")
    print_separator()
    print()
    
    # Initialize the loader
    loader = ZVMDataLoader(base_dir='zvm')
    print("✓ Initialized ZVMDataLoader with base_dir='zvm'")
    print()
    
    # Load all hosts
    print("Loading data for all hosts...")
    all_data = loader.load_all_hosts()
    print(f"✓ Loaded data for {len(all_data)} host(s)")
    print()
    
    # Display structure for each host
    for host_name, features_dict in all_data.items():
        print_separator('-')
        print(f"HOST: {host_name}")
        print_separator('-')
        print(f"Number of features: {len(features_dict)}")
        print()
        
        for feature_name, (timestamps, data) in features_dict.items():
            print(f"  Feature: {feature_name}")
            print(f"    - Number of samples: {len(timestamps)}")
            print(f"    - Time range: {timestamps[0]} to {timestamps[-1]}")
            print(f"    - Data shape: {data.shape}")
            
            # If multi-dimensional, show column info
            if data.ndim > 1 and data.shape[1] > 1:
                print(f"    - Columns: {data.shape[1]}")
                for col_idx in range(data.shape[1]):
                    col_data = data[:, col_idx]
                    print(f"      Column {col_idx}: min={col_data.min():.2f}, "
                          f"max={col_data.max():.2f}, "
                          f"mean={col_data.mean():.2f}, "
                          f"std={col_data.std():.2f}")
            else:
                # Single column statistics
                flat_data = data.flatten()
                print(f"    - Statistics:")
                print(f"      min={flat_data.min():.2f}, "
                      f"max={flat_data.max():.2f}, "
                      f"mean={flat_data.mean():.2f}, "
                      f"std={flat_data.std():.2f}")
            print()
        
        # Try to align features
        print("  Attempting to align features by timestamp...")
        try:
            common_timestamps, aligned_features, alignment_stats = loader.align_features_by_time(features_dict, round_to_seconds=5.0)
            print(f"  ✓ Successfully aligned {len(aligned_features)} features")
            print(f"  ✓ Common timestamps: {len(common_timestamps)} samples")
            print()
            
            # Show alignment statistics
            print("  Alignment statistics:")
            for feat_name in sorted(alignment_stats.keys()):
                stats = alignment_stats[feat_name]
                forward_filled_pct = (stats['forward_filled'] / stats['aligned'] * 100) if stats['aligned'] > 0 else 0
                print(f"    - {feat_name}:")
                print(f"        Original: {stats['original']}, "
                      f"After rounding: {stats['after_rounding']}, "
                      f"Aligned: {stats['aligned']}, "
                      f"Forward-filled: {stats['forward_filled']} ({forward_filled_pct:.1f}%)")
            print()
            
            # Show aligned data structure
            print("  Aligned features summary:")
            for feat_name, feat_data in aligned_features.items():
                print(f"    - {feat_name}: shape={feat_data.shape}")
            print()
            
            # Save aligned features to CSV
            if len(aligned_features) > 0:
                output_file = f"aligned_features_{host_name.replace('.', '_')}.csv"
                save_aligned_features_to_csv(common_timestamps, aligned_features, loader, output_file)
                print(f"  ✓ Saved aligned features to {output_file}")
                print()
            
        except Exception as e:
            print(f"  ✗ Failed to align features: {e}")
            print()
    
    print_separator()
    print("Exploration complete!")
    print_separator()
    
    # Example: Show how to extract specific vectors
    print()
    print("Example: Extracting specific feature vectors")
    print_separator('-')
    
    # Get first host
    first_host = list(all_data.keys())[0]
    features_dict = all_data[first_host]
    
    print(f"Host: {first_host}")
    print(f"Available features: {list(features_dict.keys())}")
    print()
    
    # Extract CPU usage if available
    if 'cpu_usage' in features_dict:
        cpu_vector = loader.get_feature_vector(features_dict, 'cpu_usage')
        print(f"CPU Usage Vector:")
        print(f"  - Shape: {cpu_vector.shape}")
        print(f"  - First 5 values: {cpu_vector[:5]}")
        print(f"  - Last 5 values: {cpu_vector[-5:]}")
        print()
    
    # Extract memory pool if available (multi-column example)
    if 'memory_pool' in features_dict:
        timestamps, data = features_dict['memory_pool']
        print(f"Memory Pool Data:")
        print(f"  - Shape: {data.shape}")
        if data.shape[1] >= 3:
            used_gross = loader.get_feature_vector(features_dict, 'memory_pool', column_index=0)
            used_net = loader.get_feature_vector(features_dict, 'memory_pool', column_index=1)
            free_mem = loader.get_feature_vector(features_dict, 'memory_pool', column_index=2)
            print(f"  - Column 0 (used_gross): min={used_gross.min():.0f}, max={used_gross.max():.0f}")
            print(f"  - Column 1 (used_net): min={used_net.min():.0f}, max={used_net.max():.0f}")
            print(f"  - Column 2 (free): min={free_mem.min():.0f}, max={free_mem.max():.0f}")
        print()


if __name__ == "__main__":
    explore_zvm_data()
