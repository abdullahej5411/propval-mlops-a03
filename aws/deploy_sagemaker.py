"""
PropVal Analytics — SageMaker Free Tier Training, Serverless Deploy & Teardown
==============================================================================
Uploads aws/sagemaker_train.py (as sourcedir.tar.gz) and CSV splits to S3,
runs a short managed SageMaker Training Job (ml.m5.xlarge, 50 hrs/mo Free Tier)
inside the sagemaker-scikit-learn:1.4-2-cpu-py3 container so training and
serving share identical scikit-learn/numpy versions, deploys a Serverless
Inference Endpoint (1024 MB memory, MaxConcurrency=2, 150k sec/mo Free Tier),
invokes it via boto3, and supports one-command teardown.

Usage:
    python aws/deploy_sagemaker.py --action deploy --role-arn <SAGEMAKER_ROLE_ARN> --region us-east-1
    python aws/deploy_sagemaker.py --action invoke --endpoint-name propval-housing-serverless --region us-east-1
    python aws/deploy_sagemaker.py --action teardown --endpoint-name propval-housing-serverless --region us-east-1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

import boto3

SAMPLE_PAYLOAD = {
    "records": [
        {
            "MedInc": 8.3252,
            "HouseAge": 41.0,
            "AveRooms": 6.9841,
            "AveBedrms": 1.0238,
            "Population": 322.0,
            "AveOccup": 2.5556,
            "Latitude": 37.88,
            "Longitude": -122.23,
        }
    ]
}


def _get_sklearn_image_uri(region: str) -> str:
    """Resolve official AWS SageMaker SKLearn 1.4-2 container URI by region."""
    account_map = {
        "us-east-1": "683313688378",
        "us-east-2": "257758044811",
        "us-west-1": "746614075791",
        "us-west-2": "246618743249",
        "eu-west-1": "141502667606",
        "eu-central-1": "492215442770",
        "ap-south-1": "720646828776",
        "ap-southeast-1": "121021644041",
        "ap-southeast-2": "783357654285",
    }
    if region not in account_map:
        raise ValueError(
            f"Unsupported region '{region}' in built-in map; pass --image-uri explicitly."
        )
    account = account_map[region]
    return f"{account}.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:1.4-2-cpu-py3"


def build_source_tarball(output_tar: Path, script_path: Path) -> Path:
    """Package aws/sagemaker_train.py at tarball root as sourcedir.tar.gz."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        shutil.copyfile(script_path, tmp_path / "sagemaker_train.py")
        output_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output_tar, "w:gz") as tar:
            tar.add(tmp_path / "sagemaker_train.py", arcname="sagemaker_train.py")
    print(f"Created SageMaker source tarball: {output_tar}")
    return output_tar


def _ensure_sagemaker_bucket(s3: object, region: str, account_id: str) -> str:
    bucket_name = f"sagemaker-{region}-{account_id}"
    try:
        s3.head_bucket(Bucket=bucket_name)
    except Exception:
        create_kwargs = {"Bucket": bucket_name}
        if region != "us-east-1":
            create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**create_kwargs)
    return bucket_name


def deploy_serverless_endpoint(
    endpoint_name: str,
    role_arn: str,
    region: str,
    memory_mb: int = 1024,
    max_concurrency: int = 2,
    training_instance: str = "ml.m5.xlarge",
    image_uri: str | None = None,
) -> None:
    """Run a SageMaker Training Job and deploy a Serverless Inference Endpoint."""
    sts = boto3.client("sts", region_name=region)
    account_id = sts.get_caller_identity()["Account"]
    s3 = boto3.client("s3", region_name=region)
    bucket_name = _ensure_sagemaker_bucket(s3, region, account_id)

    source_tar = Path("artifacts/sagemaker/sourcedir.tar.gz")
    build_source_tarball(source_tar, Path("aws/sagemaker_train.py"))
    source_key = f"propval-mlops-a03/{endpoint_name}/code/sourcedir.tar.gz"
    s3.upload_file(str(source_tar), bucket_name, source_key)
    source_s3_uri = f"s3://{bucket_name}/{source_key}"
    print(f"Uploaded source code -> {source_s3_uri}")

    input_data_config = []
    train_csvs = [
        Path("data/baseline_train.csv"),
        Path("data/new_batch.csv"),
        Path("data/eval_holdout.csv"),
    ]
    if all(p.is_file() for p in train_csvs):
        for csv_path in train_csvs:
            s3.upload_file(
                str(csv_path),
                bucket_name,
                f"propval-mlops-a03/{endpoint_name}/data/{csv_path.name}",
            )
        data_s3_uri = f"s3://{bucket_name}/propval-mlops-a03/{endpoint_name}/data/"
        print(f"Uploaded training CSV splits -> {data_s3_uri}")
        input_data_config = [
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": data_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            }
        ]

    sm = boto3.client("sagemaker", region_name=region)
    resolved_image = image_uri or _get_sklearn_image_uri(region)
    ts = int(time.time())
    job_name = f"{endpoint_name}-train-{ts}"

    job_params = {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": resolved_image,
            "TrainingInputMode": "File",
        },
        "OutputDataConfig": {
            "S3OutputPath": f"s3://{bucket_name}/propval-mlops-a03/{endpoint_name}/output"
        },
        "ResourceConfig": {
            "InstanceType": training_instance,
            "InstanceCount": 1,
            "VolumeSizeInGB": 10,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": 600},
        "HyperParameters": {
            "sagemaker_program": "sagemaker_train.py",
            "sagemaker_submit_directory": source_s3_uri,
            "seed": "42",
        },
    }
    if input_data_config:
        job_params["InputDataConfig"] = input_data_config

    sm.create_training_job(**job_params)
    print(f"Started SageMaker Training Job '{job_name}' on {training_instance}... waiting.")
    train_waiter = sm.get_waiter("training_job_completed_or_stopped")
    train_waiter.wait(TrainingJobName=job_name)

    job_desc = sm.describe_training_job(TrainingJobName=job_name)
    status = job_desc["TrainingJobStatus"]
    if status != "Completed":
        raise RuntimeError(
            f"SageMaker Training Job failed (status={status}): {job_desc.get('FailureReason')}"
        )

    model_data_url = job_desc["ModelArtifacts"]["S3ModelArtifacts"]
    print(f"Training completed! Model tarball: {model_data_url}")

    model_name = f"{endpoint_name}-model-{ts}"
    config_name = f"{endpoint_name}-cfg-{ts}"

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": resolved_image,
            "ModelDataUrl": model_data_url,
            "Environment": {
                "SAGEMAKER_PROGRAM": "sagemaker_train.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": source_s3_uri,
            },
        },
        ExecutionRoleArn=role_arn,
    )

    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "ServerlessConfig": {
                    "MemorySizeInMB": memory_mb,
                    "MaxConcurrency": max_concurrency,
                },
            }
        ],
    )

    sm.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
    print(f"Creating SageMaker Serverless Endpoint '{endpoint_name}'... waiting for InService.")
    ep_waiter = sm.get_waiter("endpoint_in_service")
    ep_waiter.wait(EndpointName=endpoint_name)
    print(f"Endpoint '{endpoint_name}' is InService!")


def invoke_endpoint(endpoint_name: str, region: str) -> None:
    """Invoke the live SageMaker Serverless Endpoint with a sample 8-feature payload."""
    runtime = boto3.client("sagemaker-runtime", region_name=region)
    start = time.perf_counter()
    resp = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(SAMPLE_PAYLOAD),
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    result = json.loads(resp["Body"].read().decode("utf-8"))
    print(f"SageMaker response ({latency_ms} ms): {json.dumps(result, indent=2)}")


def teardown_endpoint(endpoint_name: str, region: str) -> None:
    """Delete SageMaker endpoint, endpoint config, and model to guarantee zero charges."""
    sm = boto3.client("sagemaker", region_name=region)
    desc = sm.describe_endpoint(EndpointName=endpoint_name)
    config_name = desc["EndpointConfigName"]
    cfg_desc = sm.describe_endpoint_config(EndpointConfigName=config_name)
    model_names = [v["ModelName"] for v in cfg_desc.get("ProductionVariants", [])]

    sm.delete_endpoint(EndpointName=endpoint_name)
    print(f"Deleted SageMaker endpoint: {endpoint_name}")
    sm.delete_endpoint_config(EndpointConfigName=config_name)
    print(f"Deleted endpoint config: {config_name}")
    for m_name in model_names:
        sm.delete_model(ModelName=m_name)
        print(f"Deleted SageMaker model: {m_name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PropVal SageMaker Serverless helper.")
    parser.add_argument(
        "--action",
        required=True,
        choices=["package", "deploy", "invoke", "teardown"],
    )
    parser.add_argument(
        "--endpoint-name",
        default=os.getenv("SAGEMAKER_ENDPOINT_NAME", "propval-housing-serverless"),
    )
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument("--role-arn", default=os.getenv("SAGEMAKER_ROLE_ARN", ""))
    parser.add_argument("--memory-mb", type=int, default=1024, choices=[1024, 2048])
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--training-instance", default="ml.m5.xlarge")
    parser.add_argument("--image-uri", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.action == "package":
        build_source_tarball(Path("artifacts/sagemaker/sourcedir.tar.gz"), Path("aws/sagemaker_train.py"))
    elif args.action == "deploy":
        if not args.role_arn:
            raise ValueError("--role-arn is required for --action deploy.")
        deploy_serverless_endpoint(
            endpoint_name=args.endpoint_name,
            role_arn=args.role_arn,
            region=args.region,
            memory_mb=args.memory_mb,
            max_concurrency=args.max_concurrency,
            training_instance=args.training_instance,
            image_uri=args.image_uri,
        )
    elif args.action == "invoke":
        invoke_endpoint(args.endpoint_name, args.region)
    elif args.action == "teardown":
        teardown_endpoint(args.endpoint_name, args.region)
