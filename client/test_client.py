"""
PropVal Analytics — Automated FastAPI Endpoint Verification Client
==================================================================
Standalone HTTP verification suite using httpx. Verifies all six FastAPI
endpoints locally or on EC2, asserts status codes (including HTTP 422
rejection on invalid input), and prints a pass/fail summary with latencies.

Usage:
    python client/test_client.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import httpx


@dataclass
class CheckResult:
    endpoint: str
    method: str
    description: str
    expected_status: int
    actual_status: int
    latency_ms: float
    passed: bool
    detail: str = ""


VALID_PAYLOADS: List[Dict[str, float]] = [
    {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    {
        "MedInc": 5.6431,
        "HouseAge": 52.0,
        "AveRooms": 5.8174,
        "AveBedrms": 1.0734,
        "Population": 558.0,
        "AveOccup": 2.5479,
        "Latitude": 37.85,
        "Longitude": -122.25,
    },
    {
        "MedInc": 3.8462,
        "HouseAge": 28.0,
        "AveRooms": 4.9500,
        "AveBedrms": 1.0500,
        "Population": 1240.0,
        "AveOccup": 2.9100,
        "Latitude": 34.05,
        "Longitude": -118.24,
    },
]

INVALID_PAYLOAD: Dict[str, float] = {
    "MedInc": -1.5,  # Violates MedInc > 0
    "HouseAge": 25.0,
    "AveRooms": 5.2,
    "AveBedrms": 1.0,
    "Population": 400.0,
    "AveOccup": 2.5,
    "Latitude": 37.8,
    "Longitude": -122.2,
}


def _run_check(
    client: httpx.Client,
    method: str,
    endpoint: str,
    description: str,
    expected_status: int,
    validator: Callable[[Dict[str, Any]], str | None],
    json_body: Dict[str, Any] | None = None,
) -> CheckResult:
    start = time.perf_counter()
    try:
        response = client.request(method, endpoint, json=json_body)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        actual_status = response.status_code
        body = response.json()
        if actual_status != expected_status:
            return CheckResult(
                endpoint=endpoint,
                method=method,
                description=description,
                expected_status=expected_status,
                actual_status=actual_status,
                latency_ms=latency_ms,
                passed=False,
                detail=f"Expected {expected_status}, got {actual_status}: {body}",
            )
        err = validator(body)
        return CheckResult(
            endpoint=endpoint,
            method=method,
            description=description,
            expected_status=expected_status,
            actual_status=actual_status,
            latency_ms=latency_ms,
            passed=(err is None),
            detail=err or "OK",
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return CheckResult(
            endpoint=endpoint,
            method=method,
            description=description,
            expected_status=expected_status,
            actual_status=0,
            latency_ms=latency_ms,
            passed=False,
            detail=str(exc),
        )


def run_suite(base_url: str) -> int:
    url = base_url.rstrip("/")
    print(f"Running PropVal FastAPI Verification Suite against: {url}\n")

    results: List[CheckResult] = []
    with httpx.Client(base_url=url, timeout=20.0) as client:
        # 1. GET /health
        results.append(
            _run_check(
                client,
                "GET",
                "/health",
                "Server readiness & active model",
                200,
                lambda b: None
                if b.get("status") == "ok" and b.get("model_loaded") is True
                else f"Unexpected health payload: {b}",
            )
        )

        # 2. GET /model/info
        results.append(
            _run_check(
                client,
                "GET",
                "/model/info",
                "Champion metadata & R2 metric",
                200,
                lambda b: None
                if all(k in b for k in ("model_version", "model_family", "rmse", "mae", "r2"))
                else f"Missing fields in /model/info: {b}",
            )
        )

        # 3. Three valid POST /predict calls
        for idx, payload in enumerate(VALID_PAYLOADS, start=1):
            results.append(
                _run_check(
                    client,
                    "POST",
                    "/predict",
                    f"Valid single prediction #{idx}",
                    200,
                    lambda b: None
                    if isinstance(b.get("predicted_median_value"), (int, float))
                    and "inference_source" in b
                    else f"Unexpected /predict response: {b}",
                    json_body=payload,
                )
            )

        # 4. Invalid POST /predict (HTTP 422)
        results.append(
            _run_check(
                client,
                "POST",
                "/predict",
                "Invalid MedInc <= 0 rejected (422)",
                422,
                lambda b: None if "detail" in b else f"Missing detail in 422 response: {b}",
                json_body=INVALID_PAYLOAD,
            )
        )

        # 5. Batch POST /predict/batch (>= 3 records)
        results.append(
            _run_check(
                client,
                "POST",
                "/predict/batch",
                "Batch inference (3 records)",
                200,
                lambda b: None
                if len(b.get("predictions", [])) == 3
                and b.get("summary", {}).get("count") == 3
                and all(k in b.get("summary", {}) for k in ("mean", "min", "max"))
                else f"Invalid batch response: {b}",
                json_body={"records": VALID_PAYLOADS},
            )
        )

        # Allow FastAPI BackgroundTasks a brief moment to flush the JSONL audit log
        time.sleep(0.25)

        # 6. GET /stats
        results.append(
            _run_check(
                client,
                "GET",
                "/stats",
                "Live audit metrics & batch summary",
                200,
                lambda b: None
                if b.get("total_predictions_served", 0) >= 6
                and "mean_latency_ms" in b
                else f"Unexpected /stats payload: {b}",
            )
        )

        # 7. POST /model/reload
        results.append(
            _run_check(
                client,
                "POST",
                "/model/reload",
                "Hot-reload champion artifact",
                200,
                lambda b: None
                if b.get("status") == "reloaded"
                and "previous_model_version" in b
                and "new_model_version" in b
                else f"Unexpected reload response: {b}",
            )
        )

    header = f"{'METHOD':<7} {'ENDPOINT':<16} {'EXPECTED':<9} {'ACTUAL':<8} {'LATENCY':<11} {'RESULT':<7} DESCRIPTION"
    print(header)
    print("-" * len(header))
    for r in results:
        status_label = "PASS" if r.passed else "FAIL"
        print(
            f"{r.method:<7} {r.endpoint:<16} {r.expected_status:<9} "
            f"{r.actual_status:<8} {r.latency_ms:>7.2f} ms  {status_label:<7} {r.description}"
        )
        if not r.passed:
            print(f"   -> Detail: {r.detail}")

    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    print(f"\nSummary: {passed_count}/{total_count} checks passed.")
    return 0 if passed_count == total_count else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify PropVal FastAPI endpoints.")
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        help="Target FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_suite(args.base_url))
