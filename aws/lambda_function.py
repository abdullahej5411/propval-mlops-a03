"""
PropVal Analytics — AWS Lambda Serverless Validation & Proxy Handler
====================================================================
Managed runtime: Python 3.12 or 3.13 (stdlib only — no external layer needed).
Validates all 8 California Housing feature keys and forwards valid requests
to <EC2_API_URL>/predict, logging status and round-trip latency to CloudWatch.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict

REQUIRED_FEATURES = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
)


def _json_response(status_code: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def _parse_event_body(event: Dict[str, Any]) -> Dict[str, Any]:
    raw_body = event.get("body")
    if raw_body is None:
        # Support direct console test invocations passing features at top-level
        if any(k in event for k in REQUIRED_FEATURES):
            return dict(event)
        raise ValueError("Missing JSON request body.")

    if isinstance(raw_body, dict):
        return raw_body

    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")

    parsed = json.loads(raw_body)
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object.")
    return parsed


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """Validate incoming property features and proxy prediction requests to EC2 FastAPI."""
    ec2_api_url = os.environ.get("EC2_API_URL", "").strip().rstrip("/")
    if not ec2_api_url:
        print("ERROR: EC2_API_URL environment variable is not configured.")
        return _json_response(
            500,
            {"error": "Server configuration error: EC2_API_URL is not set."},
        )

    try:
        payload = _parse_event_body(event)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"VALIDATION_ERROR status=400 detail={exc}")
        return _json_response(400, {"error": f"Invalid JSON payload: {exc}"})

    missing_keys = [key for key in REQUIRED_FEATURES if key not in payload]
    if missing_keys:
        msg = f"Missing required housing feature keys: {missing_keys}"
        print(f"VALIDATION_ERROR status=400 detail={msg}")
        return _json_response(400, {"error": msg, "missing_fields": missing_keys})

    target_url = f"{ec2_api_url}/predict"
    req = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            upstream_status = resp.getcode()
            upstream_body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        roundtrip_ms = round((time.perf_counter() - start) * 1000.0, 2)
        err_raw = exc.read().decode("utf-8", errors="replace")
        print(
            f"PROXY_UPSTREAM_HTTP_ERROR status={exc.code} roundtrip_ms={roundtrip_ms} body={err_raw}"
        )
        try:
            err_json = json.loads(err_raw)
        except json.JSONDecodeError:
            err_json = {"detail": err_raw}
        return _json_response(
            exc.code,
            {
                "proxy_source": "aws-lambda",
                "upstream_status": exc.code,
                "proxy_roundtrip_ms": roundtrip_ms,
                "upstream_error": err_json,
            },
        )
    except urllib.error.URLError as exc:
        roundtrip_ms = round((time.perf_counter() - start) * 1000.0, 2)
        print(f"PROXY_CONNECTION_ERROR status=502 roundtrip_ms={roundtrip_ms} reason={exc.reason}")
        return _json_response(
            502,
            {
                "proxy_source": "aws-lambda",
                "proxy_roundtrip_ms": roundtrip_ms,
                "error": f"Failed to reach EC2 FastAPI backend: {exc.reason}",
            },
        )

    roundtrip_ms = round((time.perf_counter() - start) * 1000.0, 2)
    print(
        f"PROXY_SUCCESS status={upstream_status} roundtrip_ms={roundtrip_ms} "
        f"prediction={upstream_body.get('predicted_median_value')}"
    )

    combined = dict(upstream_body)
    combined["proxy_source"] = "aws-lambda"
    combined["upstream_status"] = upstream_status
    combined["proxy_roundtrip_ms"] = roundtrip_ms
    return _json_response(upstream_status, combined)
