# Customer Churn Prediction Model

A production-ready ML pipeline for predicting customer churn using Amazon SageMaker Pipelines with XGBoost.

## Project Structure

```
customer-churn-model/
├── data/                          # Local sample data (optional)
├── pipelines/
│   └── customerchurn/
│       ├── preprocess.py         # Data preprocessing script
│       ├── evaluate.py           # Model evaluation script
│       ├── generate_config.py    # Configuration generator
│       └── pipeline.py           # SageMaker Pipeline definition
├── notebooks/
│   ├── Customer_Churn_Modeling.ipynb        # Exploratory analysis notebook
│   └── SageMaker_Pipelines_project.ipynb    # Pipeline execution notebook
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Features

- **Automated ML Pipeline**: End-to-end pipeline from data preprocessing to model registration
- **Hyperparameter Tuning**: Bayesian optimization for XGBoost hyperparameters
- **Conditional Registration**: Models are only registered if they meet performance thresholds
- **Environment Configurations**: Separate configs for dev, staging, and production
- **Model Registry Integration**: Automatic model versioning and approval workflows

## Pipeline Architecture

```
┌─────────────────┐    ┌─────────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Preprocessing  │───▶│  Hyperparameter     │───▶│    Evaluate     │───▶│   Conditional   │
│     Step        │    │   Tuning Step       │    │     Model       │    │   Registration  │
└─────────────────┘    └─────────────────────┘    └─────────────────┘    └─────────────────┘
```

### Pipeline Steps

1. **PreprocessData**: Cleans and transforms raw customer data
   - Handles missing values
   - Creates date-based features
   - One-hot encodes categorical variables
   - Splits into train/validation/test sets

2. **HyperparameterTuning**: Finds optimal XGBoost parameters
   - Tunes: eta, max_depth, min_child_weight, alpha
   - Objective: Maximize validation AUC
   - Strategy: Bayesian optimization

3. **EvaluateModel**: Assesses model performance on test data
   - Computes: Accuracy, Precision, Recall, F1, AUC
   - Generates evaluation report for Model Registry

4. **CheckModelQuality**: Conditionally registers model
   - Registers only if AUC ≥ threshold
   - Supports manual approval workflow

## Getting Started

### Prerequisites

- AWS Account with SageMaker access
- Python 3.8+
- AWS CLI configured with appropriate credentials
- IAM role with SageMaker permissions

### Installation

```bash
# Clone the repository
git clone 
cd customer-churn-model

# Install dependencies
pip install -r requirements.txt
```

### Data Preparation

Upload your customer data to S3:

```bash
aws s3 cp data/storedata_total.csv s3://your-bucket/data/storedata_total.csv
```

### Expected Data Schema

The input CSV should contain:

| Column | Type | Description |
|--------|------|-------------|
| custid | string | Customer ID |
| retained | int | Target: 1=retained, 0=churned |
| created | datetime | Account creation date |
| firstorder | datetime | First order date |
| lastorder | datetime | Last order date |
| esent | int | Emails sent |
| eopenrate | float | Email open rate |
| eclickrate | float | Email click rate |
| avgorder | float | Average order value |
| ordfreq | float | Order frequency |
| paperless | int | Paperless billing flag |
| refill | int | Auto-refill flag |
| doorstep | int | Doorstep delivery flag |
| favday | string | Favorite shopping day |
| city | string | City code |

## Usage

### Running the Pipeline via Notebook

1. Open `notebooks/SageMaker_Pipelines_project.ipynb` in SageMaker Studio
2. Update the S3 bucket and data paths
3. Execute cells to create and run the pipeline

### Running via Command Line

```python
import sys
sys.path.append('pipelines/customerchurn')

from pipeline import get_pipeline
from generate_config import generate_config

# Generate configuration
config = generate_config(
    environment="dev",
    s3_bucket="your-bucket",
    input_data_path="s3://your-bucket/data/storedata_total.csv"
)

# Create pipeline
pipeline = get_pipeline(
    region="us-east-1",
    role="arn:aws:iam::123456789:role/SageMakerRole",
    default_bucket="your-bucket",
    config=config
)

# Deploy and execute
pipeline.upsert(role_arn=role)
execution = pipeline.start()
```

### Configuration Options

Generate environment-specific configurations:

```python
from generate_config import generate_config

# Development
dev_config = generate_config(environment="dev", s3_bucket="bucket")
# - 10 tuning jobs, AUC threshold: 0.75

# Staging
staging_config = generate_config(environment="staging", s3_bucket="bucket")
# - 15 tuning jobs, AUC threshold: 0.78

# Production
prod_config = generate_config(environment="prod", s3_bucket="bucket")
# - 20 tuning jobs, AUC threshold: 0.80
```

## Model Performance

The best model from hyperparameter tuning achieved:

| Metric | Value |
|--------|-------|
| AUC | 0.982 |
| Accuracy | ~95% |

### Best Hyperparameters (from tuning)

- `eta`: 0.65
- `max_depth`: 2
- `min_child_weight`: 4.24
- `alpha`: 1.69

## Development

### Running Preprocessing Locally

```bash
python pipelines/customerchurn/preprocess.py \
    --input-data data/storedata_total.csv \
    --train-ratio 0.7 \
    --val-ratio 0.15
```

### Running Evaluation Locally

```bash
python pipelines/customerchurn/evaluate.py \
    --model-path model.tar.gz \
    --test-path data/test/test.csv \
    --output-path evaluation/
```

## CI/CD Integration

The pipeline can be integrated with AWS CodePipeline:

1. **Source**: CodeCommit/GitHub trigger on push
2. **Build**: Run tests and linting
3. **Deploy**: Update SageMaker Pipeline
4. **Execute**: Trigger pipeline execution

## Monitoring

- **CloudWatch Logs**: All pipeline steps log to CloudWatch
- **Model Registry**: Track model versions and approval status
- **SageMaker Studio**: Visual pipeline monitoring

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request