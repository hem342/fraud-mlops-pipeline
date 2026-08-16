"""
test_api.py
-----------
Basic smoke tests for the FastAPI service. Run in CI after a model
artifact exists (see .github/workflows/ci-cd.yml which trains a small
model before running tests).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi.testclient import TestClient  # noqa: E402
from app import app  # noqa: E402

client = TestClient(app)

SAMPLE_TXN = {
    "amount": 249.99, "time_of_day_sec": 7800, "velocity_last_hour": 1,
    "distance_from_home_km": 3.2, "merchant_risk_score": 0.12,
    "V1": 0.1, "V2": -0.3, "V3": 0.05, "V4": 0.2, "V5": -0.1,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_single():
    r = client.post("/predict", json=SAMPLE_TXN)
    assert r.status_code == 200
    body = r.json()
    assert "fraud_probability" in body
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_predict_batch():
    r = client.post("/predict/batch", json=[SAMPLE_TXN, SAMPLE_TXN])
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    assert "model_version" in r.json()
