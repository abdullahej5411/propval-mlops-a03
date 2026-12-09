# PropVal Analytics — End-to-End MLOps System

Automated California residential valuation pipeline spanning **Apache Airflow (Astro)** orchestration, **FastAPI + Streamlit** local serving, and **AWS Free Tier** cloud deployment (**Amazon SageMaker AI Serverless Inference**, **Amazon EC2**, and **AWS Lambda**).

---

## Repository Architecture

```text
propval-mlops-a03/
├── dags/
│   ├── retrain_and_promote_pipeline.py   # DAG 1: Daily retraining + champion-challenger promotion
│   └── batch_scoring_pipeline.py         # DAG 2: 6-hourly batch inference + monitoring stats
├── include/
│   └── ml/
│       ├── __init__.py
│       ├── load_data.py                  # Deterministic 60/20/10/10 California Housing splits
│       ├── preprocess.py                 # Schema, null/inf, and domain-range checks + StandardScaler
│       ├── train.py                      # Ridge, RandomForestRegressor, HistGradientBoostingRegressor
│       ├── evaluate.py                   # Held-out RMSE, MAE, R² evaluation & metrics.json
│       └── pipeline_ops.py               # Shared task logic for Airflow DAGs & automated tests
├── app/
│   ├── __init__.py
│   ├── main.py                           # FastAPI service (6 endpoints, BackgroundTasks, hot reload)
│   └── schemas.py                        # Pydantic v2 validation & response contracts
├── frontend/
│   └── app.py                            # Slim Streamlit UI strictly decoupled over HTTP
├── client/
│   └── test_client.py                    # Standalone httpx verification suite
├── aws/
│   ├── sagemaker_train.py                # SageMaker Script Mode training & inference hooks
│   ├── deploy_sagemaker.py               # S3 packaging, Serverless Endpoint deploy/invoke/teardown
│   └── lambda_function.py                # Stdlib-only AWS Lambda validation & EC2 proxy
├── tests/
│   └── test_propval.py                   # Automated unit & integration tests
├── data/
│   └── .gitkeep
├── artifacts/
│   └── .gitkeep
├── Dockerfile                            # Lean non-root FastAPI container (python:3.12.15-slim)
├── Dockerfile.astro                      # Astro Runtime 3.4-1 container for Airflow 3
├── docker-compose.override.yml           # Mounts ./data and ./artifacts into Astro containers
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt                      # Exact pinned dependencies
└── README.md
```

---

## Prerequisites & Local Environment Setup

- **Python 3.11+** (verified on Python 3.12)
- **Docker Desktop** (WSL 2 backend on Windows) or Docker Engine on Linux
- **Astronomer Astro CLI** (`astro version` >= 1.40)
- **AWS Free Tier account** (for Layer 3 deployment)

Create a virtual environment and install exact pinned dependencies:

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd propval-mlops-a03

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

---

## Layer 0: Starter Pipeline (Champion v1.0 Baseline)

Partition the California Housing dataset deterministically (`random_state=42`) and train/evaluate the initial Ridge Regression Champion v1.0 baseline:

```bash
python include/ml/load_data.py --output-dir data --seed 42

python include/ml/train.py \
  --data-path data/baseline_train.csv \
  --model-name ridge \
  --output-path artifacts/champion/model.joblib

python include/ml/evaluate.py \
  --model-path artifacts/champion/model.joblib \
  --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json \
  --model-version 1.0.0 \
  --model-family Ridge
```

---

## Layer 1: Apache Airflow Orchestration (Astro)

Ensure Docker Desktop is running, then build the Astro Airflow image using `Dockerfile.astro` (so the root `Dockerfile` remains reserved for the lean FastAPI backend container) and start Airflow:

```bash
docker build -f Dockerfile.astro -t propval-airflow:3.4 .
astro dev start --image-name propval-airflow:3.4 --wait 3m
```

> `docker-compose.override.yml` automatically bind-mounts `./data` and `./artifacts` into Airflow 3's `scheduler`, `dag-processor`, `api-server`, and `triggerer` containers at `/usr/local/airflow/`.

1. Open the Airflow UI at `http://localhost:8080` and confirm zero DAG import errors.
2. Unpause and trigger **`retrain_and_promote_pipeline`** (DAG 1):
   - Merges `data/baseline_train.csv` + `data/new_batch.csv` and validates schema/domain bounds.
   - Trains **Model A (`RandomForestRegressor`)** and **Model B (`HistGradientBoostingRegressor`)** in parallel (`random_state=42`).
   - Evaluates both on `data/eval_holdout.csv` and passes lightweight metrics/paths via XCom.
   - Routes via `@task.branch` (`R² >= 0.78` and `ΔR² >= 0.005`), archiving v1.0.0 to `artifacts/archive/v1.0.0/` and promoting **v2.0.0** to `artifacts/champion/`.
3. Unpause and trigger **`batch_scoring_pipeline`** (DAG 2):
   - Validates `artifacts/champion/model.joblib`, `artifacts/champion/metrics.json`, and `data/incoming_scoring.csv`.
   - Generates predictions and fans out in parallel to `artifacts/predictions/batch_<run_id>.csv` and `artifacts/batch_stats.json`.
4. **Controlled Failure & Retry Recovery Drill**:
   - Temporarily rename `data/incoming_scoring.csv` -> `data/incoming_scoring.csv.bak` and trigger `batch_scoring_pipeline`.
   - Observe `check_inputs_and_model` fail and log retry attempts (configured with `retries=2`, `retry_delay=15s`).
   - Rename `data/incoming_scoring.csv.bak` back to `data/incoming_scoring.csv` and trigger/clear a clean recovery run.

Stop Airflow cleanly when finished with Layer 1:

```bash
astro dev stop
```

---

## Layer 2: FastAPI Local Serving, Streamlit UI & Containerization

### 1. Start FastAPI and Streamlit Locally

Terminal 1 (FastAPI backend on port `8000`):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Terminal 2 (Slim Streamlit frontend on port `8501`):

```bash
streamlit run frontend/app.py --server.port 8501
```

- Swagger UI: `http://127.0.0.1:8000/docs`
- Streamlit Card: `http://localhost:8501`

Generate a sample JSON payload:

```bash
python -c "from sklearn.datasets import fetch_california_housing; import json; d=fetch_california_housing(); print(json.dumps(dict(zip(d.feature_names, map(float, d.data[0])))))"
```

### 2. Run Automated Verification Client

```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```

### 3. Build & Verify Lean FastAPI Docker Container

```bash
docker build -t propval-api:1.0 .
docker run -d --name propval-api -p 8000:8000 propval-api:1.0

# Verify container endpoint
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.9841, "AveBedrms": 1.0238, "Population": 322.0, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23}'

# Cleanup local container before moving to AWS
docker rm -f propval-api
```

---

## Layer 3: AWS Free Tier Deployment & Mandatory Teardown

### 1. Amazon SageMaker AI (Training & Serverless Inference)

Run inside an AWS SageMaker Studio / Notebook (`ml.t3.medium`) or via CLI with an IAM role carrying SageMaker & S3 permissions:

```bash
# Train locally or inside SageMaker Studio, package model.tar.gz, upload to S3, and deploy Serverless Endpoint
python aws/deploy_sagemaker.py \
  --action deploy \
  --endpoint-name propval-housing-serverless \
  --region us-east-1 \
  --role-arn arn:aws:iam::<ACCOUNT_ID>:role/<SAGEMAKER_EXECUTION_ROLE> \
  --memory-mb 1024 \
  --max-concurrency 2

# Invoke live endpoint via boto3
python aws/deploy_sagemaker.py \
  --action invoke \
  --endpoint-name propval-housing-serverless \
  --region us-east-1
```

### 2. Amazon EC2 Containerized FastAPI Deployment

1. Provision an **Ubuntu 24.04 LTS `t3.micro`** EC2 instance with an SSH key pair and IAM Role allowing `sagemaker:InvokeEndpoint` (or configure temporary session credentials on the instance—never commit keys to Git).
2. Configure Security Group inbound rules:
   - SSH (`TCP 22`) restricted to `<YOUR_IP>/32`
   - FastAPI (`TCP 8000`) open for verification/Lambda
3. SSH into EC2, install Docker, clone the repository, build the image, and run in SageMaker mode:

```bash
sudo apt-get update && sudo apt-get install -y docker.io git
sudo usermod -aG docker ubuntu
newgrp docker

git clone <YOUR_GITHUB_REPO_URL> && cd propval-mlops-a03
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python include/ml/load_data.py --output-dir data --seed 42
python include/ml/train.py --data-path data/baseline_train.csv --model-name hist_gb --output-path artifacts/champion/model.joblib
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json --model-version 2.0.0 --model-family HistGradientBoostingRegressor

docker build -t propval-api:1.0 .
docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-housing-serverless \
  -e AWS_REGION=us-east-1 \
  propval-api:1.0
```

4. Verify remotely from your local laptop:

```bash
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```

### 3. AWS Lambda Serverless Proxy

1. Create an AWS Lambda function (Python **3.12** or **3.13** runtime) pasting `aws/lambda_function.py`.
2. Set environment variable `EC2_API_URL=http://<EC2_PUBLIC_IP>:8000`.
3. Enable a **Lambda Function URL** (`Auth type: NONE` for verification).
4. Test valid and invalid payloads from your laptop:

```bash
# Valid request
curl -i -X POST "<LAMBDA_FUNCTION_URL>" \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.9841, "AveBedrms": 1.0238, "Population": 322.0, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23}'

# Invalid request (missing MedInc -> HTTP 400)
curl -i -X POST "<LAMBDA_FUNCTION_URL>" \
  -H "Content-Type: application/json" \
  -d '{"HouseAge": 41.0, "AveRooms": 6.9841, "AveBedrms": 1.0238, "Population": 322.0, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23}'
```

### 4. Mandatory Cost Teardown

Immediately after capturing all report screenshots:

```bash
# Delete SageMaker Serverless Endpoint & Endpoint Config
python aws/deploy_sagemaker.py --action teardown --endpoint-name propval-housing-serverless --region us-east-1
```

- Delete/disable the **Lambda Function URL** (or delete the Lambda function).
- **Stop or Terminate** the EC2 `t3.micro` instance (and SageMaker Studio space/notebook if used).
- Verify zero active billable resources in AWS Console.
