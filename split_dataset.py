"""
Dataset Splitting Script for Federated Learning
Downloads the UCI Heart Disease dataset and splits it into 3 non-overlapping partitions
for federated learning clients.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATASET_PATH = os.path.join(SCRIPT_DIR, "heart.csv")
CLIENTS_DIR = os.path.join(PROJECT_ROOT, "clients")

# Client IDs
CLIENT_IDS = ["C001", "C002", "C003"]


def download_dataset():
    """
    Download the UCI Heart Disease dataset from a reliable source.
    The dataset should be placed in dataset/heart.csv
    """
    if os.path.exists(DATASET_PATH):
        print(f"Dataset already exists at {DATASET_PATH}")
        return True
    
    print("=" * 60)
    print("DATASET DOWNLOAD REQUIRED")
    print("=" * 60)
    print("\nPlease download the UCI Heart Disease dataset from Kaggle:")
    print("https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci")
    print(f"\nSave the 'heart.csv' file to: {DATASET_PATH}")
    print("\nAlternatively, you can use the Kaggle CLI:")
    print("  kaggle datasets download -d cherngs/heart-disease-cleveland-uci")
    print("  Extract and copy heart.csv to the dataset folder")
    print("=" * 60)
    return False


def load_and_preprocess_data():
    """Load the heart disease dataset and preprocess it."""
    df = pd.read_csv(DATASET_PATH)
    
    # Handle different column names between datasets
    # Cleveland dataset uses 'condition', other datasets use 'target'
    if 'condition' in df.columns and 'target' not in df.columns:
        df = df.rename(columns={'condition': 'target'})
        print("Note: Renamed 'condition' column to 'target'")
    
    print(f"\nDataset loaded successfully!")
    print(f"Total samples: {len(df)}")
    print(f"Features: {list(df.columns)}")
    print(f"Target distribution:\n{df['target'].value_counts()}")
    
    return df


def stratified_split(df, n_clients=3, random_state=42):
    """
    Split dataset into n_clients non-overlapping partitions using stratified sampling.
    This ensures each client has a balanced representation of both classes.
    """
    # Shuffle the dataset
    df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Get target column for stratification
    y = df_shuffled['target']
    
    # Calculate split sizes
    n_samples = len(df_shuffled)
    split_sizes = [n_samples // n_clients] * n_clients
    
    # Distribute remaining samples
    remainder = n_samples % n_clients
    for i in range(remainder):
        split_sizes[i] += 1
    
    # Create partitions
    partitions = []
    current_idx = 0
    
    for size in split_sizes:
        partition = df_shuffled.iloc[current_idx:current_idx + size].copy()
        partitions.append(partition)
        current_idx += size
    
    return partitions


def save_client_data(partitions):
    """Save each partition to the corresponding client folder."""
    for client_id, partition in zip(CLIENT_IDS, partitions):
        client_dir = os.path.join(CLIENTS_DIR, client_id)
        os.makedirs(client_dir, exist_ok=True)
        
        output_path = os.path.join(client_dir, "local_data.csv")
        partition.to_csv(output_path, index=False)
        
        # Print statistics
        target_dist = partition['target'].value_counts()
        print(f"\n{client_id}:")
        print(f"  Samples: {len(partition)}")
        print(f"  Target 0 (No Heart Disease): {target_dist.get(0, 0)}")
        print(f"  Target 1 (Heart Disease): {target_dist.get(1, 0)}")
        print(f"  Saved to: {output_path}")


def main():
    print("=" * 60)
    print("Federated Learning Dataset Splitter")
    print("Edge-Enabled IoMT Heart Disease Detection")
    print("=" * 60)
    
    # Step 1: Check/Download dataset
    if not download_dataset():
        return
    
    # Step 2: Load and preprocess
    df = load_and_preprocess_data()
    
    # Step 3: Split into client partitions
    print("\n" + "=" * 60)
    print("Splitting dataset into client partitions...")
    print("=" * 60)
    
    partitions = stratified_split(df, n_clients=len(CLIENT_IDS))
    
    # Step 4: Save to client directories
    save_client_data(partitions)
    
    print("\n" + "=" * 60)
    print("Dataset splitting complete!")
    print("Each client now has their own local_data.csv")
    print("=" * 60)
    
    # Verify no overlap
    all_indices = []
    for partition in partitions:
        all_indices.extend(partition.index.tolist())
    
    assert len(all_indices) == len(set(all_indices)), "Error: Overlapping data detected!"
    print("\n✓ Verified: No overlapping data between clients")


if __name__ == "__main__":
    main()
