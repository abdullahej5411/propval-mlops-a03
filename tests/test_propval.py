"""
PropVal Analytics — Automated Verification Tests
================================================
Covers starter/ML validation, pipeline_ops (DAG 1 & DAG 2 logic), FastAPI
service contract (all 6 endpoints + 422 validation + audit log + hot reload),
SageMaker inference hooks, and AWS Lambda proxy validation.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aws.lambda_function import lambda_handler
from aws.sagemaker_train import input_fn, model_fn, output_fn, predict_fn, train_and_save
from include.ml.evaluate import evaluate_model
from include.ml.load_data import export_and_partition_data
from include.ml.pipeline_ops import (
    evaluate_candidate,
    evaluate_promotion_gate,
    execute_batch_inference,
    ingest_and_validate,
    keep_champion_artifact,
    preflight_check_batch_inputs,
    promote_champion_artifact,
    train_candidate,
    write_batch_predictions_csv,
    write_monitoring_stats_json,
)
from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe
from include.ml.train import train_model


SAMPLE_RECORD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def test_validation_rejects_out_of_range_and_nulls():
    valid_df = pd.DataFrame([{**SAMPLE_RECORD, "MedHouseVal": 4.526}])
    validate_dataframe(valid_df, require_target=True)

    bad_income = valid_df.copy()
    bad_income.loc[0, "MedInc"] = -0.5
    with pytest.raises(ValueError, match="MedInc"):
        validate_dataframe(bad_income, require_target=True)

    bad_lat = valid_df.copy()
    bad_lat.loc[0, "Latitude"] = 50.0
    with pytest.raises(ValueError, match="Latitude"):
        validate_dataframe(bad_lat, require_target=True)

    with_null = valid_df.copy()
    with_null.loc[0, "AveRooms"] = None
    with pytest.raises(ValueError, match="Null values"):
        validate_dataframe(with_null, require_target=True)


def test_end_to_end_pipeline_and_fastapi(tmp_path: Path, monkeypatch):
    # 1. Partition dataset into temporary project root
    data_dir = tmp_path / "data"
    export_and_partition_data(output_dir=data_dir, seed=42)

    # 2. Train & evaluate Champion v1.0 (Ridge)
    champ_model = tmp_path / "artifacts" / "champion" / "model.joblib"
    champ_metrics = tmp_path / "artifacts" / "champion" / "metrics.json"
    train_model(data_dir / "baseline_train.csv", champ_model, model_name="ridge", random_state=42)
    v1_meta = evaluate_model(
        champ_model,
        data_dir / "eval_holdout.csv",
        champ_metrics,
        model_version="1.0.0",
        model_family="Ridge",
        random_state=42,
    )
    assert v1_meta["model_version"] == "1.0.0"

    # 3. Execute DAG 1 pipeline_ops: ingest, train A & B, evaluate, branch, promote
    ingest_meta = ingest_and_validate(tmp_path, "test_run_1")
    cand_a = train_candidate(tmp_path, ingest_meta, "random_forest", random_state=42)
    cand_b = train_candidate(tmp_path, ingest_meta, "hist_gb", random_state=42)
    eval_a = evaluate_candidate(tmp_path, cand_a)
    eval_b = evaluate_candidate(tmp_path, cand_b)

    gate = evaluate_promotion_gate(tmp_path, eval_a, eval_b)
    assert gate["should_promote"] is True
    assert gate["branch_task_id"] == "promote_challenger"
    promoted = promote_champion_artifact(tmp_path, gate)
    assert promoted["new_version"] == "2.0.0"
    assert (tmp_path / "artifacts" / "archive" / "v1.0.0" / "model.joblib").is_file()

    # Re-running DAG 1 should keep current champion
    gate_second = evaluate_promotion_gate(tmp_path, eval_a, eval_b)
    assert gate_second["should_promote"] is False
    assert gate_second["branch_task_id"] == "keep_current_champion"
    kept = keep_champion_artifact(gate_second)
    assert kept["decision"] == "kept_current_champion"

    # 4. Execute DAG 2 pipeline_ops + controlled failure check
    preflight = preflight_check_batch_inputs(tmp_path, "batch_run_1")
    scored = execute_batch_inference(tmp_path, preflight)
    csv_rel = write_batch_predictions_csv(tmp_path, scored)
    stats = write_monitoring_stats_json(tmp_path, scored)
    assert (tmp_path / csv_rel).is_file()
    assert stats["record_count"] == preflight["record_count"]
    assert stats["model_version"] == "2.0.0"

    # Controlled failure check when incoming_scoring.csv is missing
    scoring_file = data_dir / "incoming_scoring.csv"
    backup_file = data_dir / "incoming_scoring.csv.bak"
    shutil.move(scoring_file, backup_file)
    with pytest.raises(FileNotFoundError):
        preflight_check_batch_inputs(tmp_path, "batch_run_fail")
    shutil.move(backup_file, scoring_file)

    # 5. FastAPI service contract verification
    monkeypatch.setenv("MODEL_PATH", str(champ_model))
    monkeypatch.setenv("METADATA_PATH", str(champ_metrics))
    monkeypatch.setenv("BATCH_STATS_PATH", str(tmp_path / "artifacts" / "batch_stats.json"))
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "artifacts" / "prediction_log.jsonl"))
    monkeypatch.setenv("INFERENCE_MODE", "local")

    from app.main import app

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_version"] == "2.0.0"

        r_pred = client.post("/predict", json=SAMPLE_RECORD)
        assert r_pred.status_code == 200
        assert r_pred.json()["inference_source"] == "local"

        r_bad = client.post("/predict", json={**SAMPLE_RECORD, "MedInc": 0.0})
        assert r_bad.status_code == 422

        r_batch = client.post("/predict/batch", json={"records": [SAMPLE_RECORD] * 3})
        assert r_batch.status_code == 200
        assert r_batch.json()["summary"]["count"] == 3

        r_info = client.get("/model/info")
        assert r_info.status_code == 200
        assert r_info.json()["feature_names"] == FEATURE_COLUMNS

        r_stats = client.get("/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["total_predictions_served"] == 4
        assert r_stats.json()["batch_scoring_summary"]["record_count"] == stats["record_count"]

        r_reload = client.post("/model/reload")
        assert r_reload.status_code == 200
        assert r_reload.json()["new_model_version"] == "2.0.0"


def test_sagemaker_hooks_and_lambda_validation(tmp_path: Path, monkeypatch):
    sm_dir = tmp_path / "sm_model"
    train_and_save(model_dir=str(sm_dir), seed=42)
    loaded = model_fn(str(sm_dir))
    df_in = input_fn(json.dumps({"records": [SAMPLE_RECORD]}), "application/json")
    preds = predict_fn(df_in, loaded)
    out_json = json.loads(output_fn(preds, "application/json"))
    assert len(out_json["predictions"]) == 1

    # Lambda validation rejects missing feature keys with HTTP 400
    monkeypatch.setenv("EC2_API_URL", "http://127.0.0.1:8000")
    incomplete = dict(SAMPLE_RECORD)
    del incomplete["MedInc"]
    res = lambda_handler({"body": json.dumps(incomplete)}, None)
    assert res["statusCode"] == 400
    assert "MedInc" in json.loads(res["body"])["missing_fields"]
