"""
Evaluation script for Customer Churn prediction model.

This script evaluates the trained model on the test dataset and generates
performance metrics for model registry and conditional approval.
"""

import argparse
import json
import logging
import os
import pathlib
import pickle
import tarfile

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())


def load_model(model_path: str) -> xgb.Booster:
    """
    Load the trained XGBoost model from a tar.gz file.
    
    Args:
        model_path: Path to the model.tar.gz file
        
    Returns:
        Loaded XGBoost Booster model
    """
    logger.info(f"Loading model from: {model_path}")
    
    # Extract model from tar.gz
    with tarfile.open(model_path, "r:gz") as tar:
        tar.extractall(path="/tmp/model")
    
    # Load the XGBoost model
    model = xgb.Booster()
    model.load_model("/tmp/model/xgboost-model")
    
    return model


def evaluate_model(model: xgb.Booster, test_data: np.ndarray) -> dict:
    """
    Evaluate the model on test data and compute metrics.
    
    Args:
        model: Trained XGBoost Booster model
        test_data: Test data array with target in first column
        
    Returns:
        Dictionary containing evaluation metrics
    """
    logger.info("Evaluating model...")
    
    # Separate features and target
    y_true = test_data[:, 0].astype(int)
    X_test = test_data[:, 1:]
    
    # Convert to DMatrix for XGBoost
    dtest = xgb.DMatrix(X_test)
    
    # Get predictions
    y_pred_proba = model.predict(dtest)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_pred_proba)),
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = {
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1]),
    }
    
    # Classification report
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics["classification_report"] = report
    
    logger.info(f"Model Evaluation Results:")
    logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall:    {metrics['recall']:.4f}")
    logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
    logger.info(f"  AUC:       {metrics['auc']:.4f}")
    
    return metrics


def generate_evaluation_report(metrics: dict, output_path: str):
    """
    Generate and save the evaluation report in the format expected by SageMaker.
    
    Args:
        metrics: Dictionary of evaluation metrics
        output_path: Path to save the evaluation report
    """
    # Format for SageMaker Model Registry
    report_dict = {
        "binary_classification_metrics": {
            "accuracy": {"value": metrics["accuracy"], "standard_deviation": "NaN"},
            "precision": {"value": metrics["precision"], "standard_deviation": "NaN"},
            "recall": {"value": metrics["recall"], "standard_deviation": "NaN"},
            "f1": {"value": metrics["f1_score"], "standard_deviation": "NaN"},
            "auc": {"value": metrics["auc"], "standard_deviation": "NaN"},
        }
    }
    
    pathlib.Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(report_dict, f, indent=2)
    
    logger.info(f"Evaluation report saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="/opt/ml/processing/model/model.tar.gz")
    parser.add_argument("--test-path", type=str, default="/opt/ml/processing/test/test.csv")
    parser.add_argument("--output-path", type=str, default="/opt/ml/processing/evaluation")
    args = parser.parse_args()
    
    logger.info("Starting model evaluation...")
    
    # Load model
    model = load_model(args.model_path)
    
    # Load test data
    logger.info(f"Loading test data from: {args.test_path}")
    test_data = pd.read_csv(args.test_path, header=None).values
    
    # Evaluate model
    metrics = evaluate_model(model, test_data)
    
    # Generate evaluation report
    evaluation_output = os.path.join(args.output_path, "evaluation.json")
    generate_evaluation_report(metrics, evaluation_output)
    
    # Also save detailed metrics
    detailed_output = os.path.join(args.output_path, "detailed_metrics.json")
    with open(detailed_output, "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info("Model evaluation completed successfully")
