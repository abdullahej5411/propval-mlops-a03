"""
PropVal Analytics — FastAPI Inference Service
=============================================
Serves the Airflow-promoted champion model (local joblib Pipeline) or
forwards inference to an Amazon SageMaker Serverless Endpoint when
INFERENCE_MODE=sagemaker. Supports batch inference, async JSONL audit
logging via BackgroundTasks, and zero-downtime model hot reloading.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import boto3
import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    BatchSummaryStats,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    PredictResponse,
    ReloadResponse,
    StatsResponse,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("propval.api")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
_log_lock = threading.Lock()
_model_lock = threading.Lock()


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_artifacts_from_disk(
    model_path: Path,
    metadata_path: Path,
    require_model_binary: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Load model.joblib and metrics.json from disk, failing fast if missing."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Champion metadata not found at '{metadata_path}'.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = None
    if model_path.is_file():
        model = joblib.load(model_path)
    elif require_model_binary:
        raise FileNotFoundError(f"Champion model artifact not found at '{model_path}'.")

    return model, metadata


def _append_audit_log(log_path: Path, record: Dict[str, Any]) -> None:
    """Append a single JSON audit line safely from FastAPI BackgroundTasks."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record) + "\n"
        with _log_lock:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.error("Failed to write prediction audit log to %s: %s", log_path, exc)


def _read_audit_metrics(log_path: Path, startup_dt: datetime) -> Tuple[int, int, float]:
    """Compute predictions served, request count, and mean latency since startup."""
    if not log_path.is_file():
        return 0, 0, 0.0

    total_predictions = 0
    total_requests = 0
    latencies: List[float] = []

    with _log_lock:
        lines = log_path.read_text(encoding="utf-8").splitlines()

    for raw_line in lines:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            entry = json.loads(raw_line)
            ts = datetime.fromisoformat(entry["timestamp"])
            if ts < startup_dt:
                continue
            total_requests += 1
            total_predictions += int(entry.get("batch_size", 1))
            latencies.append(float(entry["latency_ms"]))
        except (ValueError, KeyError, TypeError):
            continue

    mean_latency = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    return total_predictions, total_requests, mean_latency


def _invoke_sagemaker(
    sm_client: Any,
    endpoint_name: str,
    records: List[Dict[str, float]],
) -> List[float]:
    """Invoke SageMaker Serverless Endpoint with JSON records and return predictions."""
    payload = json.dumps({"records": records})
    response = sm_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=payload,
    )
    body_bytes = response["Body"].read()
    parsed = json.loads(body_bytes.decode("utf-8"))
    if isinstance(parsed, dict) and "predictions" in parsed:
        return [float(x) for x in parsed["predictions"]]
    if isinstance(parsed, list):
        return [float(x) for x in parsed]
    raise ValueError(f"Unexpected SageMaker response payload: {parsed}")


def _run_inference(
    app_state: Any,
    records: List[HousingFeatures],
) -> Tuple[List[float], float, str]:
    """Execute inference locally or via SageMaker and return (preds, latency_ms, source)."""
    record_dicts = [rec.model_dump() for rec in records]
    inference_mode = app_state.inference_mode

    start = time.perf_counter()
    if inference_mode == "sagemaker":
        if app_state.sagemaker_client is None or not app_state.sagemaker_endpoint:
            raise HTTPException(
                status_code=503,
                detail="SageMaker mode is enabled but endpoint client is not configured.",
            )
        try:
            preds = _invoke_sagemaker(
                app_state.sagemaker_client,
                app_state.sagemaker_endpoint,
                record_dicts,
            )
        except Exception as exc:
            logger.exception("SageMaker invoke_endpoint failed")
            raise HTTPException(
                status_code=502,
                detail=f"SageMaker inference error: {exc}",
            ) from exc
        source = "sagemaker"
    else:
        with _model_lock:
            model = app_state.model
        if model is None:
            raise HTTPException(status_code=503, detail="Champion model is not loaded.")
        df_input = pd.DataFrame(record_dicts, columns=FEATURE_COLUMNS)
        raw_preds = model.predict(df_input)
        preds = [float(val) for val in raw_preds]
        source = "local"

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return preds, latency_ms, source


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load champion artifacts and configure inference backend once at startup."""
    model_path = _resolve_path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib"))
    metadata_path = _resolve_path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json"))
    batch_stats_path = _resolve_path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json"))
    prediction_log_path = _resolve_path(
        os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl")
    )
    inference_mode = os.getenv("INFERENCE_MODE", "local").strip().lower()
    if inference_mode not in {"local", "sagemaker"}:
        raise ValueError(
            f"Invalid INFERENCE_MODE '{inference_mode}'. Must be 'local' or 'sagemaker'."
        )

    app.state.model_path = model_path
    app.state.metadata_path = metadata_path
    app.state.batch_stats_path = batch_stats_path
    app.state.prediction_log_path = prediction_log_path
    app.state.inference_mode = inference_mode
    app.state.startup_dt = datetime.now(timezone.utc)

    try:
        model, metadata = _load_artifacts_from_disk(
            model_path=model_path,
            metadata_path=metadata_path,
            require_model_binary=(inference_mode == "local"),
        )
    except Exception as exc:
        logger.error("Startup failed while loading champion artifacts: %s", exc)
        raise

    app.state.model = model
    app.state.metadata = metadata

    if inference_mode == "sagemaker":
        endpoint_name = os.getenv("SAGEMAKER_ENDPOINT_NAME", "").strip()
        aws_region = os.getenv("AWS_REGION", "").strip()
        if not endpoint_name or not aws_region:
            msg = (
                "INFERENCE_MODE=sagemaker requires SAGEMAKER_ENDPOINT_NAME "
                "and AWS_REGION environment variables."
            )
            logger.error(msg)
            raise RuntimeError(msg)
        app.state.sagemaker_endpoint = endpoint_name
        app.state.aws_region = aws_region
        app.state.sagemaker_client = boto3.client("sagemaker-runtime", region_name=aws_region)
        logger.info(
            "Started PropVal API in SAGEMAKER mode (endpoint=%s, region=%s, champion=v%s)",
            endpoint_name,
            aws_region,
            metadata.get("model_version"),
        )
    else:
        app.state.sagemaker_endpoint = None
        app.state.aws_region = None
        app.state.sagemaker_client = None
        logger.info(
            "Started PropVal API in LOCAL mode (model=%s, version=v%s)",
            model_path,
            metadata.get("model_version"),
        )

    yield
    logger.info("Shutting down PropVal FastAPI service.")


app = FastAPI(
    title="PropVal Analytics — Residential Valuation API",
    description="End-to-end MLOps inference service for California Housing median valuations.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Verify service readiness and confirm the champion model is loaded."""
    with _model_lock:
        metadata = getattr(app.state, "metadata", {}) or {}
        if app.state.inference_mode == "sagemaker":
            loaded = app.state.sagemaker_client is not None
        else:
            loaded = app.state.model is not None

    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=str(metadata.get("model_version", "unknown")),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(
    payload: HousingFeatures,
    background_tasks: BackgroundTasks,
) -> PredictResponse:
    """Predict median house value ($100k units) for a single California block group."""
    preds, latency_ms, source = _run_inference(app.state, [payload])
    predicted_val = round(preds[0], 4)

    with _model_lock:
        model_version = str(app.state.metadata.get("model_version", "unknown"))

    audit_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict",
        "model_version": model_version,
        "latency_ms": latency_ms,
        "predicted_median_value": predicted_val,
        "batch_size": 1,
        "inference_source": source,
    }
    background_tasks.add_task(_append_audit_log, app.state.prediction_log_path, audit_entry)

    return PredictResponse(
        predicted_median_value=predicted_val,
        model_version=model_version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(
    payload: BatchPredictRequest,
    background_tasks: BackgroundTasks,
) -> BatchPredictResponse:
    """Predict median house values for 1 to 50 California block groups."""
    preds, latency_ms, source = _run_inference(app.state, payload.records)
    rounded_preds = [round(val, 4) for val in preds]

    summary = BatchSummaryStats(
        count=len(rounded_preds),
        mean=round(sum(rounded_preds) / len(rounded_preds), 4),
        min=round(min(rounded_preds), 4),
        max=round(max(rounded_preds), 4),
    )

    with _model_lock:
        model_version = str(app.state.metadata.get("model_version", "unknown"))

    audit_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict/batch",
        "model_version": model_version,
        "latency_ms": latency_ms,
        "batch_size": len(rounded_preds),
        "inference_source": source,
    }
    background_tasks.add_task(_append_audit_log, app.state.prediction_log_path, audit_entry)

    return BatchPredictResponse(
        predictions=rounded_preds,
        summary=summary,
        model_version=model_version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
def model_info() -> ModelInfoResponse:
    """Return active champion metadata and held-out evaluation metrics."""
    with _model_lock:
        metadata = dict(app.state.metadata)

    promotion_ts = str(
        metadata.get("promoted_at")
        or metadata.get("trained_at")
        or datetime.now(timezone.utc).isoformat()
    )
    return ModelInfoResponse(
        model_version=str(metadata["model_version"]),
        model_family=str(metadata["model_family"]),
        feature_names=list(metadata.get("feature_names", FEATURE_COLUMNS)),
        rmse=float(metadata["rmse"]),
        mae=float(metadata["mae"]),
        r2=float(metadata["r2"]),
        promotion_timestamp=promotion_ts,
        inference_mode=app.state.inference_mode,
    )


@app.get("/stats", response_model=StatsResponse, tags=["Monitoring"])
def stats() -> StatsResponse:
    """Combine live API serving audit metrics with Airflow batch-scoring summary."""
    total_preds, total_reqs, mean_latency = _read_audit_metrics(
        app.state.prediction_log_path,
        app.state.startup_dt,
    )

    batch_summary: Dict[str, Any] | None = None
    if app.state.batch_stats_path.is_file():
        try:
            batch_summary = json.loads(
                app.state.batch_stats_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            logger.warning("Could not parse batch_stats.json: %s", exc)

    return StatsResponse(
        total_predictions_served=total_preds,
        total_requests_since_startup=total_reqs,
        mean_latency_ms=mean_latency,
        startup_time=app.state.startup_dt.isoformat(),
        inference_mode=app.state.inference_mode,
        batch_scoring_summary=batch_summary,
    )


@app.post("/model/reload", response_model=ReloadResponse, tags=["Model"])
def model_reload() -> ReloadResponse:
    """Hot-reload champion model.joblib and metrics.json from disk without restart."""
    with _model_lock:
        previous_version = str(app.state.metadata.get("model_version", "unknown"))
        try:
            new_model, new_metadata = _load_artifacts_from_disk(
                model_path=app.state.model_path,
                metadata_path=app.state.metadata_path,
                require_model_binary=(app.state.inference_mode == "local"),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc

        app.state.model = new_model
        app.state.metadata = new_metadata

    new_version = str(new_metadata.get("model_version", "unknown"))
    model_family = str(new_metadata.get("model_family", "unknown"))
    reloaded_at = datetime.now(timezone.utc).isoformat()
    logger.info("Hot-reloaded champion model: v%s -> v%s (%s)", previous_version, new_version, model_family)

    return ReloadResponse(
        status="reloaded",
        previous_model_version=previous_version,
        new_model_version=new_version,
        model_family=model_family,
        reloaded_at=reloaded_at,
    )
