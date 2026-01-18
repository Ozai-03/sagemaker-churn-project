"""
Preprocessing script for Customer Churn prediction model.

This script handles data loading, cleaning, feature engineering, and dataset splitting
for training, validation, and test sets.
"""

import argparse
import logging
import os
import pathlib

import boto3
import numpy as np
import pandas as pd

logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the raw customer data.
    
    Args:
        df: Raw DataFrame containing customer data
        
    Returns:
        Preprocessed DataFrame ready for model training
    """
    logger.info("Starting data preprocessing...")
    
    # Convert datetime columns
    df["firstorder"] = pd.to_datetime(df["firstorder"], errors='coerce')
    df["lastorder"] = pd.to_datetime(df["lastorder"], errors='coerce')
    
    # Drop rows with null values
    initial_rows = len(df)
    df = df.dropna()
    logger.info(f"Dropped {initial_rows - len(df)} rows with null values")
    
    # Feature engineering: days between first and last order
    df["first_last_days_diff"] = (df['lastorder'] - df['firstorder']).dt.days
    
    # Feature engineering: days between account creation and first order
    df['created'] = pd.to_datetime(df['created'])
    df['created_first_days_diff'] = (df['created'] - df['firstorder']).dt.days
    
    # Drop unnecessary columns
    df.drop(['custid', 'created', 'firstorder', 'lastorder'], axis=1, inplace=True)
    
    # One-hot encoding for categorical columns
    df = pd.get_dummies(df, prefix=['favday', 'city'], columns=['favday', 'city'])
    
    logger.info(f"Preprocessing complete. Final shape: {df.shape}")
    
    return df


def split_datasets(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15):
    """
    Split the preprocessed data into train, validation, and test sets.
    
    Args:
        df: Preprocessed DataFrame
        train_ratio: Proportion of data for training (default: 0.7)
        val_ratio: Proportion of data for validation (default: 0.15)
        
    Returns:
        Tuple of (feature_names, train_data, validation_data, test_data)
    """
    logger.info("Splitting dataset...")
    
    # Separate target and features
    y = df.pop("retained")
    X_pre = df
    y_pre = y.to_numpy().reshape(len(y), 1)
    feature_names = list(X_pre.columns)
    
    # Concatenate target as first column (required by XGBoost)
    X = np.concatenate((y_pre, X_pre), axis=1)
    
    # Shuffle the data
    np.random.seed(42)  # For reproducibility
    np.random.shuffle(X)
    
    # Split into train, validation, test
    train_end = int(train_ratio * len(X))
    val_end = int((train_ratio + val_ratio) * len(X))
    
    train = X[:train_end]
    validation = X[train_end:val_end]
    test = X[val_end:]
    
    logger.info(f"Train size: {len(train)}, Validation size: {len(validation)}, Test size: {len(test)}")
    
    return feature_names, train, validation, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-data", type=str, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()
    
    logger.info("Starting preprocessing job...")
    
    # Define output paths (SageMaker Processing paths)
    base_dir = "/opt/ml/processing"
    
    # Read input data
    input_path = args.input_data
    logger.info(f"Reading data from: {input_path}")
    
    if input_path.startswith("s3://"):
        df = pd.read_csv(input_path)
    else:
        df = pd.read_csv(os.path.join(base_dir, "input", input_path))
    
    # Preprocess data
    df_processed = preprocess_data(df)
    
    # Split datasets
    feature_names, train, validation, test = split_datasets(
        df_processed, 
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio
    )
    
    # Save feature names
    feature_names_output = os.path.join(base_dir, "output", "feature_names.txt")
    pathlib.Path(os.path.dirname(feature_names_output)).mkdir(parents=True, exist_ok=True)
    with open(feature_names_output, "w") as f:
        f.write("\n".join(feature_names))
    
    # Save train, validation, test datasets
    train_output = os.path.join(base_dir, "train", "train.csv")
    validation_output = os.path.join(base_dir, "validation", "validation.csv")
    test_output = os.path.join(base_dir, "test", "test.csv")
    
    for path in [train_output, validation_output, test_output]:
        pathlib.Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    
    pd.DataFrame(train).to_csv(train_output, header=False, index=False)
    pd.DataFrame(validation).to_csv(validation_output, header=False, index=False)
    pd.DataFrame(test).to_csv(test_output, header=False, index=False)
    
    logger.info("Preprocessing job completed successfully")
