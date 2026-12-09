"""
PropVal Analytics — DAG 1: Automated Retraining & Champion-Challenger Promotion
=============================================================================
Merges baseline_train.csv and new_batch.csv, trains RandomForestRegressor
(Model A) and HistGradientBoostingRegressor (Model B) in parallel, evaluates
both on eval_holdout.csv, promotes the best challenger if R^2 >= 0.78 and
delta R^2 >= 0.005 over the active champion, and finishes with a join summary.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

from airflow.sdk import TriggerRule, dag, get_current_context, task

from include.ml.pipeline_ops import (
    evaluate_candidate,
    evaluate_promotion_gate,
    ingest_and_validate,
    keep_champion_artifact,
    promote_champion_artifact,
    train_candidate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Automated housing valuation retraining and champion-challenger promotion.",
    schedule="@daily",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["propval", "milestone-1", "retraining"],
)
def retrain_and_promote_pipeline():
    @task
    def ingest_and_validate_data() -> Dict[str, Any]:
        context = get_current_context()
        run_id = context.get("run_id") or context["dag_run"].run_id
        return ingest_and_validate(PROJECT_ROOT, run_id)

    @task
    def train_model_a(ingest_meta: Dict[str, Any]) -> Dict[str, Any]:
        return train_candidate(
            PROJECT_ROOT,
            ingest_meta=ingest_meta,
            model_name="random_forest",
            random_state=42,
        )

    @task
    def train_model_b(ingest_meta: Dict[str, Any]) -> Dict[str, Any]:
        return train_candidate(
            PROJECT_ROOT,
            ingest_meta=ingest_meta,
            model_name="hist_gb",
            random_state=42,
        )

    @task
    def evaluate_model_a(candidate_meta: Dict[str, Any]) -> Dict[str, Any]:
        return evaluate_candidate(PROJECT_ROOT, candidate_meta)

    @task
    def evaluate_model_b(candidate_meta: Dict[str, Any]) -> Dict[str, Any]:
        return evaluate_candidate(PROJECT_ROOT, candidate_meta)

    @task.branch
    def compare_and_select_champion(
        eval_a: Dict[str, Any],
        eval_b: Dict[str, Any],
    ) -> str:
        context = get_current_context()
        summary = evaluate_promotion_gate(PROJECT_ROOT, eval_a=eval_a, eval_b=eval_b)
        context["ti"].xcom_push(key="comparison_summary", value=summary)
        logger.info("Champion-vs-Challenger decision: %s", summary["reason"])
        return summary["branch_task_id"]

    @task
    def promote_challenger() -> Dict[str, Any]:
        context = get_current_context()
        summary = context["ti"].xcom_pull(
            task_ids="compare_and_select_champion",
            key="comparison_summary",
        )
        return promote_champion_artifact(PROJECT_ROOT, summary)

    @task
    def keep_current_champion() -> Dict[str, Any]:
        context = get_current_context()
        summary = context["ti"].xcom_pull(
            task_ids="compare_and_select_champion",
            key="comparison_summary",
        )
        return keep_champion_artifact(summary)

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary() -> Dict[str, Any]:
        context = get_current_context()
        ti = context["ti"]
        comparison = ti.xcom_pull(
            task_ids="compare_and_select_champion",
            key="comparison_summary",
        )
        promoted_out = ti.xcom_pull(task_ids="promote_challenger")
        kept_out = ti.xcom_pull(task_ids="keep_current_champion")
        outcome = promoted_out or kept_out

        run_id = context.get("run_id") or context["dag_run"].run_id
        final_summary = {
            "run_id": run_id,
            "branch_chosen": comparison["branch_task_id"] if comparison else "unknown",
            "outcome": outcome,
        }
        logger.info("Pipeline Summary: %s", final_summary)
        print(f"Pipeline Summary: {final_summary}")
        return final_summary

    ingest_meta = ingest_and_validate_data()
    cand_a = train_model_a(ingest_meta)
    cand_b = train_model_b(ingest_meta)
    eval_a = evaluate_model_a(cand_a)
    eval_b = evaluate_model_b(cand_b)

    branch = compare_and_select_champion(eval_a, eval_b)
    promote_task = promote_challenger()
    keep_task = keep_current_champion()
    summary_task = log_pipeline_summary()

    branch >> [promote_task, keep_task] >> summary_task


retrain_and_promote_pipeline()
