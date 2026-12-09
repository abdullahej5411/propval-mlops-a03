"""
PropVal Analytics — Reusable Airflow Pipeline Operations
========================================================
Pure-Python task implementations shared by Airflow DAGs and local tests.
Paths are resolved relative to the repository root so execution behaves
identically inside Astro Docker (/usr/local/airflow) and local Python.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe
from include.ml.train import MODEL_FAMILY_MAP, train_model

logger = logging.getLogger(__name__)

MIN_PROMOTION_R2 = 0.78
MIN_R2_IMPROVEMENT = 0.005


def sanitize_run_id(run_id: str) -> str:
    """Convert Airflow run_id into a filesystem-safe identifier across OSes."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id).strip("_")
    return cleaned or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def increment_major_version(version_str: str) -> str:
    """Increment the major component of a semantic version string (e.g., 1.0.0 -> 2.0.0)."""
    parts = version_str.strip().lstrip("v").split(".")
    try:
        major = int(parts[0]) + 1
    except (ValueError, IndexError):
        major = 2
    return f"{major}.0.0"


def _resolve_path(project_root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else project_root / path


def ingest_and_validate(project_root: Path, run_id: str) -> Dict[str, Any]:
    """Merge baseline_train.csv and new_batch.csv, validate schema/bounds, and persist."""
    safe_id = sanitize_run_id(run_id)
    baseline_path = project_root / "data" / "baseline_train.csv"
    new_batch_path = project_root / "data" / "new_batch.csv"

    if not baseline_path.is_file():
        raise FileNotFoundError(f"Missing baseline dataset: {baseline_path}")
    if not new_batch_path.is_file():
        raise FileNotFoundError(f"Missing new batch dataset: {new_batch_path}")

    df_base = pd.read_csv(baseline_path)
    df_new = pd.read_csv(new_batch_path)
    merged_df = pd.concat([df_base, df_new], ignore_index=True)

    validate_dataframe(merged_df, require_target=True)

    staging_dir = project_root / "artifacts" / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    merged_path = staging_dir / f"merged_train_{safe_id}.csv"
    merged_df.to_csv(merged_path, index=False)

    summary = {
        "run_id": safe_id,
        "baseline_rows": int(len(df_base)),
        "new_batch_rows": int(len(df_new)),
        "total_rows": int(len(merged_df)),
        "merged_train_path": merged_path.relative_to(project_root).as_posix(),
    }
    logger.info("Ingested and validated merged dataset: %s", summary)
    return summary


def train_candidate(
    project_root: Path,
    ingest_meta: Dict[str, Any],
    model_name: str,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train a candidate regression Pipeline and return lightweight artifact metadata."""
    safe_id = ingest_meta["run_id"]
    merged_path = _resolve_path(project_root, ingest_meta["merged_train_path"])
    candidate_rel_path = Path("artifacts") / "candidates" / safe_id / model_name / "model.joblib"
    candidate_abs_path = project_root / candidate_rel_path

    start = time.perf_counter()
    train_model(
        data_path=merged_path,
        output_path=candidate_abs_path,
        model_name=model_name,
        random_state=random_state,
    )
    duration_sec = round(time.perf_counter() - start, 3)

    meta = {
        "run_id": safe_id,
        "model_key": model_name,
        "model_family": MODEL_FAMILY_MAP[model_name],
        "model_path": candidate_rel_path.as_posix(),
        "train_rows": int(ingest_meta["total_rows"]),
        "train_duration_sec": duration_sec,
        "random_state": random_state,
    }
    logger.info("Trained candidate '%s' in %.3fs -> %s", model_name, duration_sec, candidate_rel_path)
    return meta


def evaluate_candidate(
    project_root: Path,
    candidate_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate a candidate model on data/eval_holdout.csv and return summary metrics."""
    model_rel_path = Path(candidate_meta["model_path"])
    model_abs_path = _resolve_path(project_root, model_rel_path)
    eval_path = project_root / "data" / "eval_holdout.csv"
    metrics_rel_path = model_rel_path.parent / "metrics.json"
    metrics_abs_path = project_root / metrics_rel_path

    metrics = evaluate_model(
        model_path=model_abs_path,
        eval_path=eval_path,
        metrics_path=metrics_abs_path,
        model_version=f"candidate-{candidate_meta['model_key']}",
        model_family=candidate_meta["model_family"],
        random_state=candidate_meta.get("random_state", 42),
    )

    result = {
        "run_id": candidate_meta["run_id"],
        "model_key": candidate_meta["model_key"],
        "model_family": candidate_meta["model_family"],
        "model_path": model_rel_path.as_posix(),
        "metrics_path": metrics_rel_path.as_posix(),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "eval_rows": metrics["eval_rows"],
        "random_state": metrics["random_state"],
        "trained_at": metrics["trained_at"],
    }
    logger.info("Evaluated candidate '%s': R2=%.4f RMSE=%.4f MAE=%.4f", result["model_key"], result["r2"], result["rmse"], result["mae"])
    return result


def evaluate_promotion_gate(
    project_root: Path,
    eval_a: Dict[str, Any],
    eval_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare candidate models against the current champion and decide promotion."""
    candidates = [eval_a, eval_b]
    best_challenger = max(candidates, key=lambda item: (item["r2"], -item["rmse"]))

    champion_metrics_path = project_root / "artifacts" / "champion" / "metrics.json"
    if champion_metrics_path.is_file():
        current_champion = json.loads(champion_metrics_path.read_text(encoding="utf-8"))
        current_version = str(current_champion.get("model_version", "1.0.0"))
        current_family = str(current_champion.get("model_family", "Unknown"))
        current_r2 = float(current_champion.get("r2", -1.0))
        current_rmse = float(current_champion.get("rmse", 0.0))
    else:
        current_version = "0.0.0"
        current_family = "None"
        current_r2 = -1.0
        current_rmse = 0.0

    best_r2 = float(best_challenger["r2"])
    delta_r2 = round(best_r2 - current_r2, 4)
    meets_floor = best_r2 >= MIN_PROMOTION_R2
    meets_delta = delta_r2 >= MIN_R2_IMPROVEMENT
    should_promote = meets_floor and meets_delta

    if should_promote:
        reason = (
            f"Challenger {best_challenger['model_family']} achieved R2={best_r2:.4f} "
            f"(>= {MIN_PROMOTION_R2:.2f}) and delta_R2={delta_r2:+.4f} "
            f"(>= {MIN_R2_IMPROVEMENT:.3f}) over Champion v{current_version}."
        )
    else:
        reason = (
            f"Promotion skipped: best challenger {best_challenger['model_family']} "
            f"has R2={best_r2:.4f} (threshold >= {MIN_PROMOTION_R2:.2f}) and "
            f"delta_R2={delta_r2:+.4f} (threshold >= {MIN_R2_IMPROVEMENT:.3f}) "
            f"vs Champion v{current_version} (R2={current_r2:.4f})."
        )

    return {
        "should_promote": should_promote,
        "branch_task_id": "promote_challenger" if should_promote else "keep_current_champion",
        "reason": reason,
        "current_champion": {
            "model_version": current_version,
            "model_family": current_family,
            "r2": current_r2,
            "rmse": current_rmse,
        },
        "best_challenger": best_challenger,
        "candidates": candidates,
        "delta_r2": delta_r2,
    }


def promote_champion_artifact(
    project_root: Path,
    comparison_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Archive existing champion (if present) and promote winning challenger to champion."""
    champion_dir = project_root / "artifacts" / "champion"
    champion_dir.mkdir(parents=True, exist_ok=True)
    champion_model = champion_dir / "model.joblib"
    champion_metrics = champion_dir / "metrics.json"

    old_version = comparison_summary["current_champion"]["model_version"]
    archived_dir = None
    if champion_model.is_file() or champion_metrics.is_file():
        archive_target = project_root / "artifacts" / "archive" / f"v{old_version}"
        archive_target.mkdir(parents=True, exist_ok=True)
        if champion_model.is_file():
            shutil.copyfile(champion_model, archive_target / "model.joblib")
        if champion_metrics.is_file():
            shutil.copyfile(champion_metrics, archive_target / "metrics.json")
        archived_dir = archive_target.relative_to(project_root).as_posix()

    winner = comparison_summary["best_challenger"]
    winner_model_path = _resolve_path(project_root, winner["model_path"])
    if not winner_model_path.is_file():
        raise FileNotFoundError(f"Winning challenger model missing: {winner_model_path}")

    shutil.copyfile(winner_model_path, champion_model)

    new_version = increment_major_version(old_version)
    promoted_at = datetime.now(timezone.utc).isoformat()
    updated_metadata = {
        "model_version": new_version,
        "model_family": winner["model_family"],
        "feature_names": FEATURE_COLUMNS,
        "eval_rows": winner["eval_rows"],
        "rmse": winner["rmse"],
        "mae": winner["mae"],
        "r2": winner["r2"],
        "random_state": winner.get("random_state", 42),
        "trained_at": winner["trained_at"],
        "promoted_at": promoted_at,
        "previous_version": old_version,
        "promotion_reason": comparison_summary["reason"],
    }
    champion_metrics.write_text(json.dumps(updated_metadata, indent=2), encoding="utf-8")

    result = {
        "decision": "promoted",
        "previous_version": old_version,
        "new_version": new_version,
        "model_family": winner["model_family"],
        "archived_to": archived_dir,
        "r2": winner["r2"],
        "rmse": winner["rmse"],
        "mae": winner["mae"],
        "promoted_at": promoted_at,
    }
    logger.info("Promoted challenger to Champion v%s: %s", new_version, result)
    return result


def keep_champion_artifact(comparison_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Log why promotion was skipped without modifying artifacts/champion/."""
    current = comparison_summary["current_champion"]
    best = comparison_summary["best_challenger"]
    result = {
        "decision": "kept_current_champion",
        "active_version": current["model_version"],
        "active_family": current["model_family"],
        "active_r2": current["r2"],
        "best_challenger_family": best["model_family"],
        "best_challenger_r2": best["r2"],
        "delta_r2": comparison_summary["delta_r2"],
        "reason": comparison_summary["reason"],
    }
    logger.info("Kept current champion v%s: %s", current["model_version"], comparison_summary["reason"])
    return result


# ---------------------------------------------------------------------------
# DAG 2: Scheduled Batch Inference & Monitoring Operations
# ---------------------------------------------------------------------------

def preflight_check_batch_inputs(project_root: Path, run_id: str) -> Dict[str, Any]:
    """Verify champion model, champion metadata, and incoming_scoring.csv schema."""
    model_path = project_root / "artifacts" / "champion" / "model.joblib"
    metrics_path = project_root / "artifacts" / "champion" / "metrics.json"
    input_path = project_root / "data" / "incoming_scoring.csv"

    for label, path in [
        ("champion model", model_path),
        ("champion metrics", metrics_path),
        ("incoming scoring dataset", input_path),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Pre-flight check failed — missing {label}: {path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model_version = str(metrics.get("model_version", "unknown"))

    df_scoring = pd.read_csv(input_path)
    validate_dataframe(df_scoring, require_target=False)

    safe_id = sanitize_run_id(run_id)
    summary = {
        "run_id": safe_id,
        "model_path": model_path.relative_to(project_root).as_posix(),
        "metrics_path": metrics_path.relative_to(project_root).as_posix(),
        "input_path": input_path.relative_to(project_root).as_posix(),
        "record_count": int(len(df_scoring)),
        "model_version": model_version,
    }
    logger.info("Pre-flight check passed: %s", summary)
    return summary


def execute_batch_inference(
    project_root: Path,
    preflight_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Run batch inference with active champion model and stage scored output."""
    model_path = _resolve_path(project_root, preflight_meta["model_path"])
    input_path = _resolve_path(project_root, preflight_meta["input_path"])
    safe_id = preflight_meta["run_id"]

    model = joblib.load(model_path)
    df_input = pd.read_csv(input_path)
    validate_dataframe(df_input, require_target=False)

    preds = model.predict(df_input[FEATURE_COLUMNS])
    scored_df = df_input[FEATURE_COLUMNS].copy()
    scored_df["predicted_median_value"] = [round(float(val), 4) for val in preds]
    scored_df["model_version"] = preflight_meta["model_version"]

    predictions_dir = project_root / "artifacts" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    staging_rel_path = Path("artifacts") / "predictions" / f"_staging_{safe_id}.csv"
    scored_df.to_csv(project_root / staging_rel_path, index=False)

    return {
        "run_id": safe_id,
        "staging_path": staging_rel_path.as_posix(),
        "record_count": int(len(scored_df)),
        "model_version": preflight_meta["model_version"],
    }


def write_batch_predictions_csv(
    project_root: Path,
    inference_meta: Dict[str, Any],
) -> str:
    """Persist timestamped batch predictions to artifacts/predictions/batch_<run_id>.csv."""
    staging_abs_path = _resolve_path(project_root, inference_meta["staging_path"])
    safe_id = inference_meta["run_id"]
    out_rel_path = Path("artifacts") / "predictions" / f"batch_{safe_id}.csv"
    out_abs_path = project_root / out_rel_path
    out_abs_path.parent.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(staging_abs_path, out_abs_path)
    logger.info("Saved batch predictions (%d rows) -> %s", inference_meta["record_count"], out_rel_path)
    return out_rel_path.as_posix()


def write_monitoring_stats_json(
    project_root: Path,
    inference_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute monitoring summary statistics and write artifacts/batch_stats.json."""
    staging_abs_path = _resolve_path(project_root, inference_meta["staging_path"])
    scored_df = pd.read_csv(staging_abs_path)
    preds = scored_df["predicted_median_value"]

    extreme_count = int(((preds < 0.5) | (preds > 5.0)).sum())
    stats = {
        "record_count": int(len(preds)),
        "mean_prediction": round(float(preds.mean()), 4),
        "min_prediction": round(float(preds.min()), 4),
        "max_prediction": round(float(preds.max()), 4),
        "extreme_prediction_count": extreme_count,
        "model_version": inference_meta["model_version"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    stats_path = project_root / "artifacts" / "batch_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Saved monitoring stats -> %s: %s", stats_path, stats)
    return stats
