"""Actual localhost HTTP smoke: startup, 3 routes, validation, and batch parity.

Starts a subprocess on a short-lived random localhost port and writes a report
ONLY if all checks succeed. Uses a fictional fixture, never customer data.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from liftlens.explain import FICTIONAL_PROSPECT

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "http_smoke.json"


def free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main() -> int:
    port = free_local_port()
    url = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "uvicorn", "liftlens.api:app",
           "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"]
    process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True)
    try:
        with httpx.Client(timeout=2.0) as client:
            deadline = time.monotonic() + 25
            while True:
                if process.poll() is not None:
                    raise RuntimeError("API startup exited; check the saved model and locked reports")
                try:
                    health = client.get(url + "/health")
                    if health.status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Local API startup readiness deadline exceeded")
                time.sleep(0.15)

            assert health.json()["model_loaded"] is True
            single = client.post(url + "/predict", json=FICTIONAL_PROSPECT)
            assert single.status_code == 200, single.text
            prediction = single.json()
            assert prediction["model_id"] == health.json()["model_id"]
            assert 0 <= prediction["probability"] <= 1

            batch = client.post(url + "/batch", json={"prospects": [FICTIONAL_PROSPECT] * 2})
            assert batch.status_code == 200, batch.text
            assert batch.json()["count"] == 2
            assert all(p == prediction for p in batch.json()["predictions"])

            invalids = {
                "post_call_duration": ("/predict", dict(FICTIONAL_PROSPECT, duration=44)),
                "unexpected_field": ("/predict", dict(FICTIONAL_PROSPECT, secret_key="x")),
                "unsupported_category": ("/predict", dict(FICTIONAL_PROSPECT, job="astronaut")),
                "invalid_numeric": ("/predict", dict(FICTIONAL_PROSPECT, age=-2)),
                "missing_input": ("/predict", {k: v for k, v in FICTIONAL_PROSPECT.items() if k != "age"}),
                "oversized_batch": ("/batch", {"prospects": [FICTIONAL_PROSPECT] * 26}),
                "empty_batch": ("/batch", {"prospects": []}),
            }
            for name, (route, payload) in invalids.items():
                response = client.post(url + route, json=payload)
                assert response.status_code == 422, f"{name}: {response.status_code}: {response.text}"

            evidence = {
                "status": "REAL_LOCALHOST_HTTP_PASS__FICTIONAL_PROSPECT_ONLY",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_id": prediction["model_id"],
                "model_family": prediction["model_family"],
                "calibration": prediction["calibration"],
                "checks": {
                    "health": 200, "predict": 200, "batch": 200,
                    "batch_individual_probability_parity": True,
                    **{name: 422 for name in invalids},
                },
                "limitations": ["Localhost only", "Only fictional input", "No performance/latency claims"],
            }
            REPORT.parent.mkdir(parents=True, exist_ok=True)
            REPORT.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print(f"Actual HTTP smoke: PASS; model ID: {prediction['model_id']}")
            print("/health=200, /predict=200, /batch=200; batch parity=PASS; 7 negative cases=422")
            print("Evidence: reports/http_smoke.json")
            return 0
    except (Exception, AssertionError) as exc:
        print(f"Day-6 HTTP smoke FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.communicate(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=4)


if __name__ == "__main__":
    raise SystemExit(main())
