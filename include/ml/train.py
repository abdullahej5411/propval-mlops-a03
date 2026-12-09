"""
PropVal Analytics — Model Training Script
=========================================
Trains a scikit-learn regression Pipeline and serializes it with joblib.

Prerequisite run (generates Champion v1.0 baseline on baseline_train.csv):
    python include/ml/train.py \
        --data-path data/baseline_train.csv \
        --model-name ridge \
        --output-path artifacts/champion/model.joblib

In Milestone 1, reuse build_model_pipeline() inside the Airflow retraining DAG
to train Model A (random_forest) and Model B (hist_gb) in parallel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

try:
    from include.ml.preprocess import build_preprocessor, split_features_target
except ImportError:
    from preprocess import build_preprocessor, split_features_target


MODEL_FAMILY_MAP = {
    "ridge": "Ridge",
    "random_forest": "RandomForestRegressor",
    "hist_gb": "HistGradientBoostingRegressor",
}


def build_model_pipeline(model_name: str, random_state: int = 42) -> Pipeline:
    """Construct a complete preprocessing + estimator Pipeline by model name."""
    name = model_name.lower().strip()

    if name == "ridge":
        estimator = Ridge(alpha=1.0)
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=random_state,
            n_jobs=-1,
        )
    elif name == "hist_gb":
        estimator = HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.06,
            max_depth=8,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
    else:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. "
            "Choose from: 'ridge', 'random_forest', 'hist_gb'."
        )

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )


def train_model(
    data_path: str | Path,
    output_path: str | Path,
    model_name: str = "ridge",
    random_state: int = 42,
) -> Path:
    """Load training CSV, fit the Pipeline, and save model.joblib."""
    df = pd.read_csv(data_path)
    X_train, y_train = split_features_target(df)

    pipeline = build_model_pipeline(model_name=model_name, random_state=random_state)
    pipeline.fit(X_train, y_train)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_file)

    print(
        f"Trained '{model_name}' on {len(X_train):,} rows -> saved to '{out_file}'"
    )
    return out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PropVal housing valuation model pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/baseline_train.csv",
        help="Path to the training CSV file.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="ridge",
        choices=["ridge", "random_forest", "hist_gb"],
        help="Model family to train (default: ridge).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="artifacts/champion/model.joblib",
        help="Destination path for serialized model.joblib.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        data_path=args.data_path,
        output_path=args.output_path,
        model_name=args.model_name,
        random_state=args.seed,
    )
