"""
PropVal Analytics — Amazon SageMaker AI Training & Serverless Inference Script
==============================================================================
Implements SageMaker Script Mode training (__main__) and serving hooks
(model_fn, input_fn, predict_fn, output_fn) for the winning California Housing
HistGradientBoostingRegressor Pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def build_champion_pipeline(random_state: int = 42) -> Pipeline:
    """Construct the winning preprocessing + HistGradientBoostingRegressor Pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=350,
                    learning_rate=0.06,
                    max_depth=8,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def load_training_and_eval_data(
    train_dir: str | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load CSV splits from SM_CHANNEL_TRAIN if provided, or fetch California Housing."""
    if train_dir and Path(train_dir).is_dir():
        train_files = sorted(Path(train_dir).glob("*.csv"))
        if train_files:
            frames = [pd.read_csv(f) for f in train_files if "eval" not in f.name]
            eval_files = [f for f in train_files if "eval" in f.name]
            if frames:
                train_df = pd.concat(frames, ignore_index=True)
                if eval_files:
                    eval_df = pd.read_csv(eval_files[0])
                    return (
                        train_df[FEATURE_COLUMNS],
                        train_df[TARGET_COLUMN],
                        eval_df[FEATURE_COLUMNS],
                        eval_df[TARGET_COLUMN],
                    )

    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.copy()
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)

    n = len(df)
    n_train = int(n * 0.80)
    n_eval = int(n * 0.10)
    train_df = df.iloc[:n_train]
    eval_df = df.iloc[n_train : n_train + n_eval]
    return (
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        eval_df[FEATURE_COLUMNS],
        eval_df[TARGET_COLUMN],
    )


def train_and_save(model_dir: str, train_dir: str | None = None, seed: int = 42) -> Path:
    """Fit the champion pipeline and serialize model.joblib + metrics.json to model_dir."""
    X_train, y_train, X_eval, y_eval = load_training_and_eval_data(train_dir=train_dir, seed=seed)

    pipeline = build_champion_pipeline(random_state=seed)
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_eval)
    metrics = {
        "model_version": "2.0.0-sagemaker",
        "model_family": "HistGradientBoostingRegressor",
        "feature_names": FEATURE_COLUMNS,
        "train_rows": int(len(X_train)),
        "eval_rows": int(len(X_eval)),
        "rmse": round(float(np.sqrt(mean_squared_error(y_eval, preds))), 4),
        "mae": round(float(mean_absolute_error(y_eval, preds)), 4),
        "r2": round(float(r2_score(y_eval, preds)), 4),
        "random_state": seed,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(pipeline, model_path)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"Saved SageMaker champion model to '{model_path}' | "
        f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, R2={metrics['r2']:.4f}"
    )
    return model_path


# ---------------------------------------------------------------------------
# SageMaker Serving Entrypoint Functions
# ---------------------------------------------------------------------------

def model_fn(model_dir: str) -> Any:
    """Load the serialized scikit-learn Pipeline from SageMaker model_dir."""
    model_path = Path(model_dir) / "model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Expected model artifact at '{model_path}'")
    return joblib.load(model_path)


def input_fn(request_body: str | bytes, request_content_type: str = "application/json") -> pd.DataFrame:
    """Deserialize JSON payloads (single record, record list, or instances matrix) into a DataFrame."""
    if "application/json" not in request_content_type:
        raise ValueError(f"Unsupported content type: {request_content_type}")

    raw = request_body.decode("utf-8") if isinstance(request_body, (bytes, bytearray)) else request_body
    payload = json.loads(raw)

    if isinstance(payload, dict):
        if "records" in payload:
            rows: List[Dict[str, Any]] = payload["records"]
            return pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        if "instances" in payload:
            return pd.DataFrame(payload["instances"], columns=FEATURE_COLUMNS)
        return pd.DataFrame([payload], columns=FEATURE_COLUMNS)

    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            return pd.DataFrame(payload, columns=FEATURE_COLUMNS)
        return pd.DataFrame(payload, columns=FEATURE_COLUMNS)

    raise ValueError("Unsupported JSON payload shape for SageMaker input_fn.")


def predict_fn(input_data: pd.DataFrame, model: Any) -> np.ndarray:
    """Run inference using the loaded scikit-learn Pipeline."""
    return model.predict(input_data[FEATURE_COLUMNS])


def output_fn(prediction: np.ndarray, response_content_type: str = "application/json") -> str:
    """Serialize predictions as JSON for FastAPI and boto3 clients."""
    if "application/json" not in response_content_type and "*/*" not in response_content_type:
        raise ValueError(f"Unsupported accept type: {response_content_type}")
    preds_list = [round(float(val), 4) for val in np.asarray(prediction).ravel()]
    return json.dumps({"predictions": preds_list})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SageMaker training script for PropVal.")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "artifacts/sagemaker"),
    )
    parser.add_argument(
        "--train",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", ""),
    )
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    train_and_save(
        model_dir=args.model_dir,
        train_dir=args.train or None,
        seed=args.seed,
    )
