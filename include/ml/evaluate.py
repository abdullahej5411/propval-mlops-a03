"""
PropVal Analytics — Model Evaluation Script
===========================================
Evaluates a serialized scikit-learn Pipeline on eval_holdout.csv, computes
RMSE, MAE, and R², and writes a structured metrics.json artifact matching
the service contract for Airflow promotion and FastAPI /model/info.

Prerequisite run (evaluates Champion v1.0 baseline):
    python include/ml/evaluate.py \
        --model-path artifacts/champion/model.joblib \
        --eval-path data/eval_holdout.csv \
        --metrics-path artifacts/champion/metrics.json \
        --model-version 1.0.0 \
        --model-family Ridge
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from include.ml.preprocess import FEATURE_COLUMNS, split_features_target
except ImportError:
    from preprocess import FEATURE_COLUMNS, split_features_target


def evaluate_model(
    model_path: str | Path,
    eval_path: str | Path,
    metrics_path: str | Path | None = None,
    model_version: str = "1.0.0",
    model_family: str = "Ridge",
    random_state: int = 42,
    promoted_at: str | None = None,
) -> Dict[str, Any]:
    """Load model.joblib, score eval_holdout.csv, and optionally save metrics.json."""
    model = joblib.load(model_path)
    df_eval = pd.read_csv(eval_path)
    X_eval, y_eval = split_features_target(df_eval)

    preds = model.predict(X_eval)
    rmse = float(np.sqrt(mean_squared_error(y_eval, preds)))
    mae = float(mean_absolute_error(y_eval, preds))
    r2 = float(r2_score(y_eval, preds))

    now_iso = datetime.now(timezone.utc).isoformat()
    metadata: Dict[str, Any] = {
        "model_version": model_version,
        "model_family": model_family,
        "feature_names": FEATURE_COLUMNS,
        "eval_rows": int(len(X_eval)),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "random_state": random_state,
        "trained_at": now_iso,
        "promoted_at": promoted_at or now_iso,
    }

    if metrics_path is not None:
        out_file = Path(metrics_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Saved evaluation metadata to '{out_file}'")

    print(
        f"Evaluation [{model_family} v{model_version}] -> "
        f"RMSE: {metadata['rmse']:.4f} | MAE: {metadata['mae']:.4f} | R2: {metadata['r2']:.4f}"
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PropVal model pipeline on held-out data."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/champion/model.joblib",
        help="Path to the serialized model.joblib file.",
    )
    parser.add_argument(
        "--eval-path",
        type=str,
        default="data/eval_holdout.csv",
        help="Path to the held-out evaluation CSV file.",
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="artifacts/champion/metrics.json",
        help="Destination path for metrics.json.",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="1.0.0",
        help="Semantic version string for this model (default: 1.0.0).",
    )
    parser.add_argument(
        "--model-family",
        type=str,
        default="Ridge",
        help="Human-readable model family name (default: Ridge).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed recorded in metadata (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(
        model_path=args.model_path,
        eval_path=args.eval_path,
        metrics_path=args.metrics_path,
        model_version=args.model_version,
        model_family=args.model_family,
        random_state=args.seed,
    )
