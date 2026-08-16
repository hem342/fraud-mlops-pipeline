"""
app.py
------
FastAPI serving layer for the fraud-detection model.

Loads the latest locally-saved model artifact by default (models/latest_model.joblib),
but can be pointed at the MLflow Model Registry "Production" alias by setting
MODEL_SOURCE=mlflow.

Run:
    uvicorn src.app:app --reload --port 8000

Endpoints:
    GET  /health           -> liveness check
    POST /predict           -> single transaction fraud score
    POST /predict/batch     -> batch scoring
    GET  /model/info        -> which model version is currently serving
"""
import os
import sys
from datetime import datetime, timezone
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(__file__))
from features import prepare_X_y, RAW_FEATURES  # noqa: E402

MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "local")  # "local" or "mlflow"
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "latest_model.joblib")
MLFLOW_MODEL_URI = os.environ.get("MLFLOW_MODEL_URI", "models:/fraud-detector/Production")
FRAUD_THRESHOLD = float(os.environ.get("FRAUD_THRESHOLD", "0.5"))

app = FastAPI(
    title="Fraud Detection API",
    description="Serves an XGBoost credit-card-fraud classifier tracked via MLflow.",
    version="1.0.0",
)

_model = None
_model_version_label = "unloaded"


def load_model():
    global _model, _model_version_label
    if MODEL_SOURCE == "mlflow":
        import mlflow.pyfunc
        _model = mlflow.pyfunc.load_model(MLFLOW_MODEL_URI)
        _model_version_label = MLFLOW_MODEL_URI
    else:
        if not os.path.exists(LOCAL_MODEL_PATH):
            raise FileNotFoundError(
                f"No model found at {LOCAL_MODEL_PATH}. Run `python src/train.py` first."
            )
        _model = joblib.load(LOCAL_MODEL_PATH)
        _model_version_label = f"local:{os.path.getmtime(LOCAL_MODEL_PATH)}"


@app.on_event("startup")
def on_startup():
    load_model()


class Transaction(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount")
    time_of_day_sec: float = Field(..., ge=0, le=86400)
    velocity_last_hour: int = Field(..., ge=0)
    distance_from_home_km: float = Field(..., ge=0)
    merchant_risk_score: float = Field(..., ge=0, le=1)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float

    class Config:
        json_schema_extra = {
            "example": {
                "amount": 249.99, "time_of_day_sec": 7800, "velocity_last_hour": 1,
                "distance_from_home_km": 3.2, "merchant_risk_score": 0.12,
                "V1": 0.1, "V2": -0.3, "V3": 0.05, "V4": 0.2, "V5": -0.1,
            }
        }


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    model_version: str
    scored_at: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/model/info")
def model_info():
    return {"model_source": MODEL_SOURCE, "model_version": _model_version_label,
            "threshold": FRAUD_THRESHOLD}


def _score(df: pd.DataFrame) -> List[float]:
    X, _ = prepare_X_y(df.assign(is_fraud=0))  # dummy target column, dropped internally
    if MODEL_SOURCE == "mlflow":
        proba = _model.predict(X)  # pyfunc models return array; adapt if needed
        proba = [p if isinstance(p, float) else p[1] for p in proba]
    else:
        proba = _model.predict_proba(X)[:, 1].tolist()
    return proba


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([txn.model_dump()])
    proba = _score(df)[0]
    return PredictionResponse(
        is_fraud=proba >= FRAUD_THRESHOLD,
        fraud_probability=round(float(proba), 6),
        model_version=_model_version_label,
        scored_at=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/predict/batch")
def predict_batch(transactions: List[Transaction]):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([t.model_dump() for t in transactions])
    probs = _score(df)
    return [
        {"is_fraud": p >= FRAUD_THRESHOLD, "fraud_probability": round(float(p), 6)}
        for p in probs
    ]
