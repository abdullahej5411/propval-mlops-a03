"""
PropVal Analytics — SageMaker Serverless Packaging, Deployment & Teardown Helper
================================================================================
Packages a trained model.joblib + inference code into model.tar.gz, uploads it
to the default SageMaker S3 bucket, creates a SageMaker Serverless Inference
Endpoint (1024 MB memory, max concurrency 2), verifies invocation via boto3,
and supports one-command resource teardown.

Run inside a SageMaker Studio/Notebook instance or locally with AWS credentials:
    python aws/deploy_sagemaker.py --action deploy --role-arn <SAGEMAKER_ROLE_ARN>
    python aws/deploy_sagemaker.py --action invoke --endpoint-name propval-housing-serverless
    python aws/deploy_sagemaker.py --action teardown --endpoint-name propval-housing-serverless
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

from aws.sagemaker_train import train_and_save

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


def build_model_tarball(output_tar: Path, script_path: Path) -> Path:
    """Train winning model and bundle model.joblib + code/inference.py into model.tar.gz."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_and_save(model_dir=str(tmp_path), seed=42)
        code_dir = tmp_path / "code"
        code_dir.mkdir(exist_ok=True)
        shutil.copy2(script_path, code_dir / "inference.py")

        output_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output_tar, "w:gz") as tar:
            for item in tmp_path.iterdir():
                tar.add(item, arcname=item.name)

    print(f"Created SageMaker model archive: {output_tar}")
    return output_tar


def _get_sklearn_image_uri(region: str) -> str:
    """Resolve official AWS SageMaker SKLearn inference container URI via boto3/registry map."""
    account_map = {
        "us-east-1": "683313688378",
        "us-east-2": "257758044811",
        "us-west-1": "746614075791",
        "us-west-2": "246618743249",
        "eu-west-1": "141502667606",
        "eu-central-1": "492215442770",
        "ap-south-1": "720646828776",
        "ap-southeast-1": "121021644041",
    }
    if region not in account_map:
        raise ValueError(
            f"Unsupported region '{region}' in built-in map; pass --image-uri explicitly."
        )
    account = account_map[region]
    return f"{account}.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"


def deploy_serverless_endpoint(
    endpoint_name: str,
    role_arn: str,
    region: str,
    memory_mb: int = 1024,
    max_concurrency: int = 2,
    image_uri: str | None = None,
) -> None:
    """Upload model.tar.gz to S3 and deploy a SageMaker Serverless Inference Endpoint."""
    sts = boto3.client("sts", region_name=region)
    account_id = sts.get_caller_identity()["Account"]
    bucket_name = f"sagemaker-{region}-{account_id}"

    s3 = boto3.client("s3", region_name=region)
    try:
        s3.head_bucket(Bucket=bucket_name)
    except Exception:
        create_kwargs = {"Bucket": bucket_name}
        if region != "us-east-1":
            create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**create_kwargs)

    tar_local = Path("artifacts/sagemaker/model.tar.gz")
    build_model_tarball(tar_local, Path("aws/sagemaker_train.py"))

    s3_key = f"propval-mlops-a03/{endpoint_name}/model.tar.gz"
    s3.upload_file(str(tar_local), bucket_name, s3_key)
    model_data_url = f"s3://{bucket_name}/{s3_key}"
    print(f"Uploaded model.tar.gz -> {model_data_url}")

    sm = boto3.client("sagemaker", region_name=region)
    resolved_image = image_uri or _get_sklearn_image_uri(region)
    ts = int(time.time())
    model_name = f"{endpoint_name}-model-{ts}"
    config_name = f"{endpoint_name}-cfg-{ts}"

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": resolved_image,
            "ModelDataUrl": model_data_url,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": model_data_url,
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
    waiter = sm.get_waiter("endpoint_in_service")
    waiter.wait(EndpointName=endpoint_name)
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
    """Delete SageMaker endpoint (and config/model if desired) to prevent charges."""
    sm = boto3.client("sagemaker", region_name=region)
    desc = sm.describe_endpoint(EndpointName=endpoint_name)
    config_name = desc["EndpointConfigName"]
    sm.delete_endpoint(EndpointName=endpoint_name)
    print(f"Deleted SageMaker endpoint: {endpoint_name}")
    sm.delete_endpoint_config(EndpointConfigName=config_name)
    print(f"Deleted endpoint config: {config_name}")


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
    parser.add_argument("--image-uri", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.action == "package":
        build_model_tarball(Path("artifacts/sagemaker/model.tar.gz"), Path("aws/sagemaker_train.py"))
    elif args.action == "deploy":
        if not args.role_arn:
            raise ValueError("--role-arn is required for --action deploy.")
        deploy_serverless_endpoint(
            endpoint_name=args.endpoint_name,
            role_arn=args.role_arn,
            region=args.region,
            memory_mb=args.memory_mb,
            max_concurrency=args.max_concurrency,
            image_uri=args.image_uri,
        )
    elif args.action == "invoke":
        invoke_endpoint(args.endpoint_name, args.region)
    elif args.action == "teardown":
        teardown_endpoint(args.endpoint_name, args.region)
