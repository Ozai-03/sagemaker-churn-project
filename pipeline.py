"""
SageMaker Pipeline definition for Customer Churn prediction model.

This module defines a complete MLOps pipeline including:
- Data preprocessing
- Model training with hyperparameter tuning
- Model evaluation
- Conditional model registration
"""

import os
from typing import Optional

import boto3
import sagemaker
from sagemaker import image_uris
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.tuner import ContinuousParameter, HyperparameterTuner, IntegerParameter
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterFloat, ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, TuningStep

from generate_config import PipelineConfig, generate_config


def get_session(region: Optional[str] = None, default_bucket: Optional[str] = None):
    """
    Get SageMaker session with optional custom bucket.
    
    Args:
        region: AWS region
        default_bucket: Default S3 bucket name
        
    Returns:
        SageMaker Session object
    """
    boto_session = boto3.Session(region_name=region)
    sagemaker_client = boto_session.client("sagemaker")
    runtime_client = boto_session.client("sagemaker-runtime")
    
    return sagemaker.Session(
        boto_session=boto_session,
        sagemaker_client=sagemaker_client,
        sagemaker_runtime_client=runtime_client,
        default_bucket=default_bucket,
    )


def get_pipeline(
    region: str,
    role: str,
    default_bucket: str,
    pipeline_name: str = "CustomerChurnPipeline",
    model_package_group_name: str = "CustomerChurnModelGroup",
    base_job_prefix: str = "CustomerChurn",
    config: Optional[PipelineConfig] = None,
) -> Pipeline:
    """
    Create the SageMaker Pipeline for Customer Churn prediction.
    
    Args:
        region: AWS region
        role: IAM role ARN for SageMaker
        default_bucket: Default S3 bucket
        pipeline_name: Name of the pipeline
        model_package_group_name: Name of the model package group
        base_job_prefix: Prefix for job names
        config: Pipeline configuration object
        
    Returns:
        SageMaker Pipeline object
    """
    sagemaker_session = get_session(region, default_bucket)
    
    if config is None:
        config = generate_config(environment="dev", s3_bucket=default_bucket)
    
    # ============================================================================
    # Pipeline Parameters
    # ============================================================================
    
    processing_instance_count = ParameterInteger(
        name="ProcessingInstanceCount",
        default_value=config.infrastructure.processing_instance_count,
    )
    
    processing_instance_type = ParameterString(
        name="ProcessingInstanceType",
        default_value=config.infrastructure.processing_instance_type,
    )
    
    training_instance_type = ParameterString(
        name="TrainingInstanceType",
        default_value=config.infrastructure.instance_type,
    )
    
    training_instance_count = ParameterInteger(
        name="TrainingInstanceCount",
        default_value=config.infrastructure.instance_count,
    )
    
    input_data = ParameterString(
        name="InputData",
        default_value=config.data.input_data_path,
    )
    
    model_approval_status = ParameterString(
        name="ModelApprovalStatus",
        default_value="PendingManualApproval",
    )
    
    auc_threshold = ParameterFloat(
        name="AucThreshold",
        default_value=config.model_approval_threshold,
    )
    
    # ============================================================================
    # Preprocessing
    # ============================================================================
    
    sklearn_processor = SKLearnProcessor(
        framework_version="1.2-1",
        instance_type=processing_instance_type,
        instance_count=processing_instance_count,
        role=role,
        sagemaker_session=sagemaker_session,
        base_job_name=f"{base_job_prefix}/preprocess",
    )
    
    step_preprocess = ProcessingStep(
        name="PreprocessData",
        processor=sklearn_processor,
        inputs=[
            ProcessingInput(
                source=input_data,
                destination="/opt/ml/processing/input",
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="train",
                source="/opt/ml/processing/train",
                destination=f"s3://{default_bucket}/{base_job_prefix}/data/train",
            ),
            ProcessingOutput(
                output_name="validation",
                source="/opt/ml/processing/validation",
                destination=f"s3://{default_bucket}/{base_job_prefix}/data/validation",
            ),
            ProcessingOutput(
                output_name="test",
                source="/opt/ml/processing/test",
                destination=f"s3://{default_bucket}/{base_job_prefix}/data/test",
            ),
            ProcessingOutput(
                output_name="feature_names",
                source="/opt/ml/processing/output",
                destination=f"s3://{default_bucket}/{base_job_prefix}/data/output",
            ),
        ],
        code="preprocess.py",
        job_arguments=[
            "--input-data", "/opt/ml/processing/input/storedata_total.csv",
            "--train-ratio", str(config.data.train_ratio),
            "--val-ratio", str(config.data.validation_ratio),
        ],
    )
    
    # ============================================================================
    # Training with Hyperparameter Tuning
    # ============================================================================
    
    # Get XGBoost container image
    xgboost_image = image_uris.retrieve(
        framework="xgboost",
        region=region,
        version="1.5-1",
    )
    
    # Fixed hyperparameters
    fixed_hyperparameters = {
        "eval_metric": config.hyperparameters.eval_metric,
        "objective": config.hyperparameters.objective,
        "num_round": config.hyperparameters.num_round,
        "rate_drop": config.hyperparameters.rate_drop,
        "tweedie_variance_power": config.hyperparameters.tweedie_variance_power,
    }
    
    # Create estimator
    xgboost_estimator = Estimator(
        image_uri=xgboost_image,
        role=role,
        instance_count=training_instance_count,
        instance_type=training_instance_type,
        hyperparameters=fixed_hyperparameters,
        output_path=f"s3://{default_bucket}/{base_job_prefix}/output",
        sagemaker_session=sagemaker_session,
        base_job_name=f"{base_job_prefix}/train",
    )
    
    # Hyperparameter ranges for tuning
    hyperparameter_ranges = {
        "eta": ContinuousParameter(config.tuning.eta_min, config.tuning.eta_max),
        "min_child_weight": ContinuousParameter(
            config.tuning.min_child_weight_min, 
            config.tuning.min_child_weight_max
        ),
        "alpha": ContinuousParameter(config.tuning.alpha_min, config.tuning.alpha_max),
        "max_depth": IntegerParameter(config.tuning.max_depth_min, config.tuning.max_depth_max),
    }
    
    # Create tuner
    tuner = HyperparameterTuner(
        estimator=xgboost_estimator,
        objective_metric_name=config.tuning.objective_metric_name,
        hyperparameter_ranges=hyperparameter_ranges,
        max_jobs=config.tuning.max_jobs,
        max_parallel_jobs=config.tuning.max_parallel_jobs,
        strategy="Bayesian",
        objective_type="Maximize",
        base_tuning_job_name=f"{base_job_prefix}-tune",
    )
    
    step_tuning = TuningStep(
        name="HyperparameterTuning",
        tuner=tuner,
        inputs={
            "train": TrainingInput(
                s3_data=step_preprocess.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri,
                content_type="text/csv",
            ),
            "validation": TrainingInput(
                s3_data=step_preprocess.properties.ProcessingOutputConfig.Outputs["validation"].S3Output.S3Uri,
                content_type="text/csv",
            ),
        },
    )
    
    # ============================================================================
    # Model Evaluation
    # ============================================================================
    
    evaluation_processor = ScriptProcessor(
        image_uri=xgboost_image,
        command=["python3"],
        instance_type=processing_instance_type,
        instance_count=1,
        role=role,
        sagemaker_session=sagemaker_session,
        base_job_name=f"{base_job_prefix}/evaluate",
    )
    
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )
    
    step_evaluate = ProcessingStep(
        name="EvaluateModel",
        processor=evaluation_processor,
        inputs=[
            ProcessingInput(
                source=step_tuning.get_top_model_s3_uri(
                    top_k=0,
                    s3_bucket=default_bucket,
                    prefix=f"{base_job_prefix}/output",
                ),
                destination="/opt/ml/processing/model",
            ),
            ProcessingInput(
                source=step_preprocess.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
                destination="/opt/ml/processing/test",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/evaluation",
                destination=f"s3://{default_bucket}/{base_job_prefix}/evaluation",
            ),
        ],
        code="evaluate.py",
        property_files=[evaluation_report],
    )
    
    # ============================================================================
    # Conditional Model Registration
    # ============================================================================
    
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=f"s3://{default_bucket}/{base_job_prefix}/evaluation/evaluation.json",
            content_type="application/json",
        )
    )
    
    step_register = RegisterModel(
        name="RegisterModel",
        estimator=xgboost_estimator,
        model_data=step_tuning.get_top_model_s3_uri(
            top_k=0,
            s3_bucket=default_bucket,
            prefix=f"{base_job_prefix}/output",
        ),
        content_types=["text/csv"],
        response_types=["text/csv"],
        inference_instances=["ml.t2.medium", "ml.m5.large"],
        transform_instances=["ml.m5.large"],
        model_package_group_name=model_package_group_name,
        approval_status=model_approval_status,
        model_metrics=model_metrics,
    )
    
    # Condition: Only register model if AUC >= threshold
    condition_auc = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=step_evaluate.name,
            property_file=evaluation_report,
            json_path="binary_classification_metrics.auc.value",
        ),
        right=auc_threshold,
    )
    
    step_conditional_register = ConditionStep(
        name="CheckModelQuality",
        conditions=[condition_auc],
        if_steps=[step_register],
        else_steps=[],
    )
    
    # ============================================================================
    # Create Pipeline
    # ============================================================================
    
    pipeline = Pipeline(
        name=pipeline_name,
        parameters=[
            processing_instance_count,
            processing_instance_type,
            training_instance_type,
            training_instance_count,
            input_data,
            model_approval_status,
            auc_threshold,
        ],
        steps=[
            step_preprocess,
            step_tuning,
            step_evaluate,
            step_conditional_register,
        ],
        sagemaker_session=sagemaker_session,
    )
    
    return pipeline


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", type=str, required=True)
    parser.add_argument("--role", type=str, required=True)
    parser.add_argument("--default-bucket", type=str, required=True)
    parser.add_argument("--pipeline-name", type=str, default="CustomerChurnPipeline")
    parser.add_argument("--model-package-group", type=str, default="CustomerChurnModelGroup")
    parser.add_argument("--environment", type=str, default="dev", choices=["dev", "staging", "prod"])
    
    args = parser.parse_args()
    
    # Generate config
    config = generate_config(
        environment=args.environment,
        s3_bucket=args.default_bucket,
    )
    
    # Create pipeline
    pipeline = get_pipeline(
        region=args.region,
        role=args.role,
        default_bucket=args.default_bucket,
        pipeline_name=args.pipeline_name,
        model_package_group_name=args.model_package_group,
        config=config,
    )
    
    # Upsert pipeline
    pipeline.upsert(role_arn=args.role)
    
    print(f"Pipeline '{args.pipeline_name}' created/updated successfully")
    