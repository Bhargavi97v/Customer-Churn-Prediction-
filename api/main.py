
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
from fastapi import FastAPI
from api.schemas import CustomerFeatures, PredictionResponse, BatchPredictionRequest, BatchPredictionResponse



MODEL_PATH = Path("models/churn_pipeline.joblib")
THRESH_PATH = Path("reports/threshold.json")
LOG_PATH = Path("logs/predictions.jsonl")

MODEL_VERSION = "v1.0.0"  # bump when you retrain


def load_threshold(default: float = 0.5) -> float:
    if THRESH_PATH.exists():
        data = json.loads(THRESH_PATH.read_text(encoding="utf-8"))
        return float(data.get("threshold", default))
    return default


app = FastAPI(title="Churn Prediction Service", version=MODEL_VERSION)

pipeline = None
threshold = None


@app.on_event("startup")
def _startup() -> None:
    global pipeline, threshold
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run: python -m src.train")

    pipeline = joblib.load(MODEL_PATH)
    threshold = load_threshold(0.5)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not LOG_PATH.exists():
        LOG_PATH.write_text("", encoding="utf-8")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "threshold": threshold,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures) -> PredictionResponse:
    start = time.perf_counter()

    # Convert Pydantic model -> single-row DataFrame-like structure
    row = payload.model_dump()

    # scikit-learn pipeline expects a DataFrame
    import pandas as pd  # local import keeps startup light
    X = pd.DataFrame([row])

    prob = float(pipeline.predict_proba(X)[:, 1][0])
    label = "High risk" if prob >= float(threshold) else "Low risk"

    latency_ms = (time.perf_counter() - start) * 1000.0

    log_record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "latency_ms": round(latency_ms, 2),
        "model_version": MODEL_VERSION,
        "threshold_used": float(threshold),
        "churn_probability": prob,
        "churn_label": label,
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_record) + "\n")

    return PredictionResponse(
        churn_probability=prob,
        churn_label=label,
        threshold_used=float(threshold),
        model_version=MODEL_VERSION,
    )

@app.post("/predict_batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    start = time.perf_counter()

    import pandas as pd
    rows = [r.model_dump() for r in payload.records]
    X = pd.DataFrame(rows)

    probs = pipeline.predict_proba(X)[:, 1].tolist()

    outputs = []
    for prob in probs:
        prob = float(prob)
        label = "High risk" if prob >= float(threshold) else "Low risk"
        outputs.append(
            PredictionResponse(
                churn_probability=prob,
                churn_label=label,
                threshold_used=float(threshold),
                model_version=MODEL_VERSION,
            )
        )

    latency_ms = (time.perf_counter() - start) * 1000.0
    log_record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "latency_ms": round(latency_ms, 2),
        "model_version": MODEL_VERSION,
        "threshold_used": float(threshold),
        "batch_size": len(outputs),
        "endpoint": "/predict_batch",
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_record) + "\n")

    return BatchPredictionResponse(predictions=outputs)
