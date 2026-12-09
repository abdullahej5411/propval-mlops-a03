"""
PropVal Analytics — Slim Streamlit Frontend Card
================================================
Communicates strictly over HTTP with the FastAPI backend (API_BASE_URL).
Never imports joblib or loads model artifacts directly.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="PropVal Analytics — Housing Valuation",
    page_icon="🏠",
    layout="wide",
)


def _api_get(path: str) -> tuple[int, Dict[str, Any]]:
    resp = httpx.get(f"{API_BASE_URL}{path}", timeout=10.0)
    return resp.status_code, resp.json()


def _api_post(path: str, json_body: Dict[str, Any] | None = None) -> tuple[int, Dict[str, Any]]:
    resp = httpx.post(f"{API_BASE_URL}{path}", json=json_body, timeout=15.0)
    return resp.status_code, resp.json()


st.title("PropVal Analytics — Residential Valuation Card")
st.caption(f"Connected strictly via HTTP to FastAPI backend: `{API_BASE_URL}`")

left_col, right_col = st.columns([1.2, 1.0], gap="large")

with left_col:
    st.subheader("1. Property Valuation Input")
    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        with c1:
            med_inc = st.number_input("MedInc (median income, $10k)", value=8.3252, format="%.4f")
            house_age = st.number_input("HouseAge (years)", value=41.0, format="%.1f")
            ave_rooms = st.number_input("AveRooms (rooms / household)", value=6.9841, format="%.4f")
            ave_bedrms = st.number_input("AveBedrms (bedrooms / household)", value=1.0238, format="%.4f")
        with c2:
            population = st.number_input("Population (block group)", value=322.0, format="%.1f")
            ave_occup = st.number_input("AveOccup (occupants / household)", value=2.5556, format="%.4f")
            latitude = st.number_input("Latitude (32.0 to 42.5)", value=37.88, format="%.4f")
            longitude = st.number_input("Longitude (-125.0 to -114.0)", value=-122.23, format="%.4f")

        submitted = st.form_submit_button("Predict Valuation", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
        }
        try:
            status_code, data = _api_post("/predict", json_body=payload)
            if status_code == 200:
                val_100k = data["predicted_median_value"]
                usd_est = val_100k * 100_000
                st.success(
                    f"Predicted Median House Value: **{val_100k:.4f}** "
                    f"(${usd_est:,.0f} USD)"
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Model Version", f"v{data['model_version']}")
                m2.metric("Latency (ms)", f"{data['latency_ms']:.2f}")
                m3.metric("Inference Source", data["inference_source"])
            else:
                st.error(f"Validation / API Error (HTTP {status_code}):")
                st.json(data)
        except Exception as exc:
            st.error(f"Request to FastAPI failed: {exc}")

with right_col:
    st.subheader("2. Model & Batch Stats Card")
    c_refresh, c_reload = st.columns(2)
    refresh_clicked = c_refresh.button("Refresh Stats", use_container_width=True)
    reload_clicked = c_reload.button("Reload Champion Model", use_container_width=True)

    if reload_clicked:
        try:
            status_code, reload_data = _api_post("/model/reload")
            if status_code == 200:
                st.success(
                    f"Reloaded champion: v{reload_data['previous_model_version']} -> "
                    f"v{reload_data['new_model_version']} ({reload_data['model_family']})"
                )
                st.json(reload_data)
            else:
                st.error(f"Reload failed (HTTP {status_code}): {reload_data}")
        except Exception as exc:
            st.error(f"Reload request failed: {exc}")

    try:
        info_code, model_info = _api_get("/model/info")
        stats_code, stats_data = _api_get("/stats")

        if info_code == 200:
            st.markdown("**Active Champion Metadata**")
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Version", f"v{model_info['model_version']}")
            mc2.metric("R²", f"{model_info['r2']:.4f}")
            mc3.metric("RMSE", f"{model_info['rmse']:.4f}")
            st.caption(
                f"Family: `{model_info['model_family']}` | MAE: `{model_info['mae']:.4f}` | "
                f"Mode: `{model_info['inference_mode']}`"
            )
            st.caption(f"Promoted at: `{model_info['promotion_timestamp']}`")
        else:
            st.warning(f"Could not load /model/info (HTTP {info_code})")

        st.divider()
        if stats_code == 200:
            st.markdown("**Live API Serving Metrics**")
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Predictions Served", stats_data["total_predictions_served"])
            sc2.metric("Requests", stats_data["total_requests_since_startup"])
            sc3.metric("Mean Latency (ms)", f"{stats_data['mean_latency_ms']:.2f}")

            st.markdown("**Latest Airflow Batch Summary**")
            batch = stats_data.get("batch_scoring_summary")
            if batch:
                bc1, bc2, bc3 = st.columns(3)
                bc1.metric("Batch Records", batch["record_count"])
                bc2.metric("Mean Pred", f"{batch['mean_prediction']:.4f}")
                bc3.metric("Extreme Count", batch["extreme_prediction_count"])
                st.caption(
                    f"Min: `{batch['min_prediction']:.4f}` | Max: `{batch['max_prediction']:.4f}` | "
                    f"Model: `v{batch['model_version']}` | Generated: `{batch['generated_at']}`"
                )
            else:
                st.info("No Airflow batch_stats.json found yet. Run DAG 2 to populate batch stats.")
        else:
            st.warning(f"Could not load /stats (HTTP {stats_code})")
    except Exception as exc:
        st.error(f"Could not reach FastAPI server at {API_BASE_URL}: {exc}")

    if refresh_clicked:
        st.toast("Stats refreshed from FastAPI!")
