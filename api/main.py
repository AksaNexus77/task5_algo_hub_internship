"""
main.py
-------
FastAPI backend serving the trained Crop Recommendation model.

Run locally:
    uvicorn api.main:app --reload --port 8004

Endpoints:
    GET  /health          -> service health check
    GET  /model-info       -> best model name + metrics + class list
    POST /predict          -> single prediction (top crop + full ranking)
    POST /predict-batch    -> batch predictions
"""

import logging
import sys
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import settings
from src.preprocessing import engineer_features  # noqa: E402

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AlgoHub Task 5 — Crop Recommendation API",
    description="Production-style FastAPI service recommending crops for given soil/climate conditions.",
    version="1.0.0",
)

_model = None
_metadata = None
_label_encoder = None


def get_model():
    global _model, _metadata, _label_encoder
    if _model is None:
        _model = joblib.load(settings.model_path)
        _label_encoder = joblib.load(Path(settings.model_dir) / "label_encoder.joblib")
        with open(settings.metadata_path) as f:
            _metadata = json.load(f)
        logger.info("Loaded model: %s", _metadata.get("best_model"))
    return _model, _metadata, _label_encoder


class SoilConditions(BaseModel):
    N: float = Field(..., ge=0, le=200, description="Nitrogen content in soil")
    P: float = Field(..., ge=0, le=200, description="Phosphorus content in soil")
    K: float = Field(..., ge=0, le=250, description="Potassium content in soil")
    temperature: float = Field(..., ge=0, le=50, description="Temperature in Celsius")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity percentage")
    ph: float = Field(..., ge=3.0, le=10.0, description="Soil pH")
    rainfall: float = Field(..., ge=0, le=400, description="Rainfall in mm")


class CropProbability(BaseModel):
    crop: str
    probability: float


class PredictionResponse(BaseModel):
    recommended_crop: str
    confidence: float
    top_5: List[CropProbability]
    model_used: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    _, metadata, _ = get_model()
    return metadata


def _prepare_input(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame([payload])
    df = engineer_features(df)
    return df


@app.post("/predict", response_model=PredictionResponse)
def predict(conditions: SoilConditions):
    model, metadata, label_encoder = get_model()
    try:
        df = _prepare_input(conditions.model_dump())
        probs = model.predict_proba(df)[0]
        top_idx = np.argsort(probs)[::-1][:5]
        top_crops = [
            CropProbability(crop=label_encoder.classes_[i], probability=round(float(probs[i]), 4))
            for i in top_idx
        ]
        return PredictionResponse(
            recommended_crop=top_crops[0].crop,
            confidence=top_crops[0].probability,
            top_5=top_crops,
            model_used=metadata["best_model"],
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict-batch")
def predict_batch(conditions_list: List[SoilConditions]):
    model, metadata, label_encoder = get_model()
    try:
        df = pd.DataFrame([c.model_dump() for c in conditions_list])
        df = engineer_features(df)
        probs = model.predict_proba(df)
        predictions = []
        for row_probs in probs:
            top_idx = np.argsort(row_probs)[::-1][:5]
            top_crops = [
                {"crop": label_encoder.classes_[i], "probability": round(float(row_probs[i]), 4)}
                for i in top_idx
            ]
            predictions.append({
                "recommended_crop": top_crops[0]["crop"],
                "confidence": top_crops[0]["probability"],
                "top_5": top_crops,
            })
        return {"predictions": predictions, "model_used": metadata["best_model"]}
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=400, detail=str(exc))
