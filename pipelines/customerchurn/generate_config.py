"""
Configuration generator for Customer Churn SageMaker Pipeline.

This script generates pipeline configuration based on environment and parameters.
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class HyperparameterConfig:
    """Configuration for XGBoost hyperparameters."""
    
    # Fixed hyperparameters
    eval_metric: str = "auc"
    objective: str = "binary:logistic"
    num_round: str = "100"
    rate_drop: str = "0.3"
    tweedie_variance_power: str = "1.4"


@dataclass
class HyperparameterTuningConfig:
    """Configuration for hyperparameter tuning ranges."""
    
    eta_min: float = 0.0
    eta_max: float = 1.0
    min_child_weight_min: float = 1.0
    min_child_weight_max: float = 10.0
    alpha_min: float = 0.0
    alpha_max: float = 2.0
    max_depth_min: int = 1
    max_depth_max: int = 10
    
    max_jobs: int = 10
    max_parallel_jobs: int = 2
    objective_metric_name: str = "validation:auc"


@dataclass
class InfrastructureConfig:
    """Configuration for AWS infrastructure."""
    
    instance_type: str = "ml.m4.xlarge"
    instance_count: int = 1
    processing_instance_type: str = "ml.m5.xlarge"
    processing_instance_count: int = 1


@dataclass
class DataConfig:
    """Configuration for data paths and splits."""
    
    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    
    input_data_path: str = ""
    output_data_prefix: str = "data"


@dataclass
class PipelineConfig:
    """Main pipeline configuration."""
    
    model_name: str = "churn_model"
    environment: str = "dev"
    pipeline_name: str = "CustomerChurnPipeline"
    
    # Model approval threshold (minimum AUC to approve model)
    model_approval_threshold: float = 0.75
    
    # Sub-configurations
    hyperparameters: HyperparameterConfig = field(default_factory=HyperparameterConfig)
    tuning: HyperparameterTuningConfig = field(default_factory=HyperparameterTuningConfig)
    infrastructure: InfrastructureConfig = field(default_factory=InfrastructureConfig)
    data: DataConfig = field(default_factory=DataConfig)


def generate_config(
    environment: str = "dev",
    s3_bucket: Optional[str] = None,
    model_name: str = "churn_model",
    input_data_path: Optional[str] = None,
) -> PipelineConfig:
    """
    Generate pipeline configuration for the specified environment.
    
    Args:
        environment: Deployment environment (dev, staging, prod)
        s3_bucket: S3 bucket name for data storage
        model_name: Name of the model
        input_data_path: S3 path to input data
        
    Returns:
        PipelineConfig object with all settings
    """
    config = PipelineConfig(
        model_name=model_name,
        environment=environment,
        pipeline_name=f"CustomerChurn-{environment}",
    )
    
    # Environment-specific overrides
    if environment == "prod":
        config.tuning.max_jobs = 20
        config.tuning.max_parallel_jobs = 4
        config.infrastructure.instance_type = "ml.m5.xlarge"
        config.model_approval_threshold = 0.80
    elif environment == "staging":
        config.tuning.max_jobs = 15
        config.tuning.max_parallel_jobs = 3
        config.model_approval_threshold = 0.78
    else:  # dev
        config.tuning.max_jobs = 10
        config.tuning.max_parallel_jobs = 2
        config.model_approval_threshold = 0.75
    
    # Set data paths if provided
    if s3_bucket:
        if input_data_path:
            config.data.input_data_path = input_data_path
        else:
            config.data.input_data_path = f"s3://{s3_bucket}/data/storedata_total.csv"
    
    return config


def config_to_dict(config: PipelineConfig) -> dict:
    """Convert PipelineConfig to dictionary."""
    return {
        "model_name": config.model_name,
        "environment": config.environment,
        "pipeline_name": config.pipeline_name,
        "model_approval_threshold": config.model_approval_threshold,
        "hyperparameters": asdict(config.hyperparameters),
        "tuning": asdict(config.tuning),
        "infrastructure": asdict(config.infrastructure),
        "data": asdict(config.data),
    }


def save_config(config: PipelineConfig, output_path: str):
    """Save configuration to JSON file."""
    config_dict = config_to_dict(config)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"Configuration saved to: {output_path}")


def load_config(config_path: str) -> dict:
    """Load configuration from JSON file."""
    with open(config_path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SageMaker Pipeline configuration")
    parser.add_argument("--environment", type=str, default="dev", choices=["dev", "staging", "prod"])
    parser.add_argument("--s3-bucket", type=str, help="S3 bucket name")
    parser.add_argument("--model-name", type=str, default="churn_model")
    parser.add_argument("--input-data-path", type=str, help="S3 path to input data")
    parser.add_argument("--output", type=str, default="config.json", help="Output configuration file path")
    
    args = parser.parse_args()
    
    config = generate_config(
        environment=args.environment,
        s3_bucket=args.s3_bucket,
        model_name=args.model_name,
        input_data_path=args.input_data_path,
    )
    
    save_config(config, args.output)
    
    # Print configuration summary
    print("\nConfiguration Summary:")
    print(f"  Environment: {config.environment}")
    print(f"  Model Name: {config.model_name}")
    print(f"  Pipeline Name: {config.pipeline_name}")
    print(f"  Max Tuning Jobs: {config.tuning.max_jobs}")
    print(f"  Approval Threshold (AUC): {config.model_approval_threshold}")