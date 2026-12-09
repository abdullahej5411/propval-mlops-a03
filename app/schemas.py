"""
PropVal Analytics — FastAPI Pydantic v2 Request & Response Schemas
==================================================================
Enforces strict feature naming and realistic California Housing bounds
for incoming inference payloads (HTTP 422 on invalid or missing inputs).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HousingFeatures(BaseModel):
    """Input schema matching the 8 California Housing dataset features."""

    model_config = ConfigDict(extra="ignore")

    MedInc: float = Field(..., gt=0.0, le=50.0, description="Median income in block group (tens of thousands USD)")
    HouseAge: float = Field(..., ge=0.0, le=100.0, description="Median house age in block group (years)")
    AveRooms: float = Field(..., gt=0.0, le=200.0, description="Average number of rooms per household")
    AveBedrms: float = Field(..., gt=0.0, le=50.0, description="Average number of bedrooms per household")
    Population: float = Field(..., gt=0.0, le=100000.0, description="Block group population")
    AveOccup: float = Field(..., gt=0.0, le=2000.0, description="Average number of household members")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="Block group latitude (California)")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="Block group longitude (California)")

    @field_validator("*", mode="after")
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Feature value must be finite (not NaN or infinity).")
        return float(value)


class BatchPredictRequest(BaseModel):
    """Batch inference payload accepting between 1 and 50 housing records."""

    records: List[HousingFeatures] = Field(..., min_length=1, max_length=50)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class PredictResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchSummaryStats(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummaryStats
    model_version: str
    latency_ms: float
    inference_source: str


class ModelInfoResponse(BaseModel):
    model_version: str
    model_family: str
    feature_names: List[str]
    rmse: float
    mae: float
    r2: float
    promotion_timestamp: str
    inference_mode: str


class StatsResponse(BaseModel):
    total_predictions_served: int
    total_requests_since_startup: int
    mean_latency_ms: float
    startup_time: str
    inference_mode: str
    batch_scoring_summary: Optional[Dict[str, Any]] = None


class ReloadResponse(BaseModel):
    status: str
    previous_model_version: str
    new_model_version: str
    model_family: str
    reloaded_at: str
