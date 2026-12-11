"""
PropVal Analytics - Fallback SageMaker Serverless Deploy (local training)
=========================================================================
Use when the account has 0 quota for SageMaker *training job* instances.

1. Trains the champion HistGradientBoostingRegressor pipeline locally
   (aws/sagemaker_train.py -> train_and_save) on the same data/*.csv splits.
2. Packages model.joblib + metrics.json into model.tar.gz and uploads it to S3.
3. Registers a SageMaker model (sagemaker-scikit-learn 1.4-2 container, with
   aws/sagemaker_train.py providing model_fn/input_fn/predict_fn/output_fn),
   creates a Serverless endpoint config and the endpoint.

Run from the project root, with scikit-learn==1.4.2 installed locally so the
pickle matches the serving container:

    python aws/deploy_local_model.py --role-arn <ROLE_ARN> --region ap-southeast-2

Invoke / teardown reuse aws/deploy_sagemaker.py (--action invoke / teardown).
"""

from __future__ import annotations

import argparse
import io
import shutil
import tarfile
import time
from pathlib import Path

import boto3

import sagemaker_train  # aws/sagemaker_train.py (same folder)
from deploy_sagemaker import (  # aws/deploy_sagemaker.py (same folder)
    _ensure_sagemaker_bucket,
    _get_sklearn_image_uri,
)

CSV_SPLITS = ("baseline_train.csv", "new_batch.csv", "eval_holdout.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--region", default="ap-southeast-2")
    parser.add_argument("--endpoint-name", default="propval-housing-serverless")
    parser.add_argument("--memory-mb", type=int, default=1024, choices=[1024, 2048])
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--image-uri", default=None)
    parser.add_argument("--skip-endpoint", action="store_true", help="Package and upload only.")
    args = parser.parse_args()

    work = Path("artifacts/sagemaker_local")
    if work.exists():
        shutil.rmtree(work)
    model_dir = work / "model"
    train_dir = work / "train"
    train_dir.mkdir(parents=True)

    # ---- 1. Train locally on the same CSV splits the managed job would use
    csvs = [Path("data") / name for name in CSV_SPLITS]
    if all(p.is_file() for p in csvs):
        for p in csvs:
            shutil.copyfile(p, train_dir / p.name)
        train_arg = str(train_dir)
    else:
        print("data/*.csv splits not found - falling back to California Housing download.")
        train_arg = None
    sagemaker_train.train_and_save(model_dir=str(model_dir), train_dir=train_arg, seed=42)

    # ---- 2. Package model.tar.gz (include code/sagemaker_train.py + code/setup.py) and upload to S3
    model_tar = work / "model.tar.gz"
    setup_code = b'from setuptools import setup\nsetup(name="sagemaker_train", version="1.0.0", py_modules=["sagemaker_train"])\n'
    with tarfile.open(model_tar, "w:gz") as tar:
        for name in ("model.joblib", "metrics.json"):
            tar.add(model_dir / name, arcname=name)
        tar.add(Path("aws/sagemaker_train.py"), arcname="code/sagemaker_train.py")
        info = tarfile.TarInfo(name="code/setup.py")
        info.size = len(setup_code)
        tar.addfile(info, io.BytesIO(setup_code))
    print(f"Packaged {model_tar}")

    sts = boto3.client("sts", region_name=args.region)
    account_id = sts.get_caller_identity()["Account"]
    s3 = boto3.client("s3", region_name=args.region)
    bucket = _ensure_sagemaker_bucket(s3, args.region, account_id)

    prefix = f"propval-mlops-a03/{args.endpoint_name}"
    model_key = f"{prefix}/output/model.tar.gz"
    s3.upload_file(str(model_tar), bucket, model_key)
    model_data_url = f"s3://{bucket}/{model_key}"
    print(f"Uploaded model artifact -> {model_data_url}")

    if args.skip_endpoint:
        return

    # ---- 3. Model + serverless endpoint config + endpoint
    sm = boto3.client("sagemaker", region_name=args.region)
    image = args.image_uri or _get_sklearn_image_uri(args.region)
    ts = int(time.time())
    model_name = f"{args.endpoint_name}-model-{ts}"
    config_name = f"{args.endpoint_name}-cfg-{ts}"

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": image,
            "ModelDataUrl": model_data_url,
            "Environment": {
                "SAGEMAKER_PROGRAM": "sagemaker_train.py",
                "PYTHONUSERBASE": "/tmp/pyuser",
                "PYTHONPATH": "/tmp/pyuser/lib/python3.10/site-packages:/opt/ml/model/code",
            },
        },
        ExecutionRoleArn=args.role_arn,
    )
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "ServerlessConfig": {
                    "MemorySizeInMB": args.memory_mb,
                    "MaxConcurrency": args.max_concurrency,
                },
            }
        ],
    )
    sm.create_endpoint(EndpointName=args.endpoint_name, EndpointConfigName=config_name)
    print(f"Creating Serverless Endpoint '{args.endpoint_name}'... waiting for InService.")
    sm.get_waiter("endpoint_in_service").wait(EndpointName=args.endpoint_name)
    print(f"Endpoint '{args.endpoint_name}' is InService!")


if __name__ == "__main__":
    main()
