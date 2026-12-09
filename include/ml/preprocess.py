"""
PropVal Analytics — Data Validation & Preprocessing Module
==========================================================
Provides schema validation, null/infinity checks, California domain-range
assertions, and the shared scikit-learn preprocessing transformer so
preprocessing always travels inside the serialized model Pipeline.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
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

# (min_val, min_inclusive, max_val, max_inclusive)
FEATURE_BOUNDS: Dict[str, Tuple[float, bool, float, bool]] = {
    "MedInc": (0.0, False, 50.0, True),
    "HouseAge": (0.0, True, 100.0, True),
    "AveRooms": (0.0, False, 200.0, True),
    "AveBedrms": (0.0, False, 50.0, True),
    "Population": (0.0, False, 100000.0, True),
    "AveOccup": (0.0, False, 2000.0, True),
    "Latitude": (32.0, True, 42.5, True),
    "Longitude": (-125.0, True, -114.0, True),
}
TARGET_BOUNDS: Tuple[float, bool, float, bool] = (0.0, False, 10.0, True)


def _check_series_bounds(
    series: pd.Series,
    col_name: str,
    bounds: Tuple[float, bool, float, bool],
) -> str | None:
    """Return an error description if any value in series violates bounds."""
    min_val, min_inc, max_val, max_inc = bounds
    low_ok = series >= min_val if min_inc else series > min_val
    high_ok = series <= max_val if max_inc else series < max_val
    invalid_mask = ~(low_ok & high_ok)
    if invalid_mask.any():
        bad_count = int(invalid_mask.sum())
        low_op = ">=" if min_inc else ">"
        high_op = "<=" if max_inc else "<"
        return (
            f"{col_name}: {bad_count} row(s) outside valid domain "
            f"({low_op} {min_val} and {high_op} {max_val})"
        )
    return None


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate column schema, non-empty shape, null/inf values, dtypes, and domain bounds."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    non_finite = [
        col for col in expected if not np.isfinite(df[col].to_numpy(dtype=float)).all()
    ]
    if non_finite:
        raise ValueError(f"Non-finite (inf/-inf) values detected in columns: {non_finite}")

    violations = []
    for col in FEATURE_COLUMNS:
        err = _check_series_bounds(df[col], col, FEATURE_BOUNDS[col])
        if err:
            violations.append(err)

    if require_target:
        err = _check_series_bounds(df[TARGET_COLUMN], TARGET_COLUMN, TARGET_BOUNDS)
        if err:
            violations.append(err)

    if violations:
        raise ValueError("Domain validation failed: " + "; ".join(violations))


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled DataFrame and return ordered (X, y)."""
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return a reusable scikit-learn preprocessing pipeline for numeric features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
