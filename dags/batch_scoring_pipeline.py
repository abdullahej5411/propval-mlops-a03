"""
PropVal Analytics — DAG 2: Scheduled Batch Inference & Monitoring Summary
=========================================================================
Validates champion model artifacts and incoming_scoring.csv, runs batch
predictions, and fans out in parallel to save timestamped CSV predictions
and compute monitoring statistics consumed by FastAPI GET /stats.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

from airflow.sdk import dag, get_current_context, task

from include.ml.pipeline_ops import (
    execute_batch_inference,
    preflight_check_batch_inputs,
    write_batch_predictions_csv,
    write_monitoring_stats_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dag(
    dag_id="batch_scoring_pipeline",
    description="Scheduled batch inference and prediction monitoring summary.",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=15),
    },
    tags=["propval", "milestone-1", "batch-scoring"],
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model() -> Dict[str, Any]:
        context = get_current_context()
        run_id = context.get("run_id") or context["dag_run"].run_id
        return preflight_check_batch_inputs(PROJECT_ROOT, run_id)

    @task
    def run_batch_inference(preflight_meta: Dict[str, Any]) -> Dict[str, Any]:
        return execute_batch_inference(PROJECT_ROOT, preflight_meta)

    @task
    def save_batch_predictions(inference_meta: Dict[str, Any]) -> str:
        return write_batch_predictions_csv(PROJECT_ROOT, inference_meta)

    @task
    def compute_monitoring_stats(inference_meta: Dict[str, Any]) -> Dict[str, Any]:
        return write_monitoring_stats_json(PROJECT_ROOT, inference_meta)

    preflight_meta = check_inputs_and_model()
    scored_meta = run_batch_inference(preflight_meta)
    save_batch_predictions(scored_meta)
    compute_monitoring_stats(scored_meta)


batch_scoring_pipeline()
