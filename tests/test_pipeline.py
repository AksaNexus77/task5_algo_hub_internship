"""
test_pipeline.py
-----------------
Unit + integration tests covering data generation, preprocessing,
model artifact integrity, and the FastAPI endpoints.
"""

import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from generate_data import generate_crop_data, CROP_PROFILES
from preprocessing import engineer_features
from api.main import app
from config.settings import settings

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "N": 80.0, "P": 45.0, "K": 40.0, "temperature": 25.0,
    "humidity": 82.0, "ph": 6.4, "rainfall": 220.0,
}


class TestDataGeneration:
    def test_shape_and_columns(self):
        df = generate_crop_data(n_samples=200)
        assert "label" in df.columns
        assert set(df.columns) == {"N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"}

    def test_all_crops_present(self):
        df = generate_crop_data(n_samples=2000)
        assert set(df["label"].unique()) == set(CROP_PROFILES.keys())

    def test_features_within_plausible_ranges(self):
        df = generate_crop_data(n_samples=500)
        assert df["ph"].dropna().between(3.5, 9.5).all()
        assert df["humidity"].dropna().between(5, 100).all()


class TestPreprocessing:
    def test_engineer_features_adds_columns(self):
        df = generate_crop_data(n_samples=50)
        df_eng = engineer_features(df)
        for col in ["npk_ratio", "temp_humidity_index"]:
            assert col in df_eng.columns

    def test_no_crash_on_missing_values(self):
        df = generate_crop_data(n_samples=50)
        df.loc[0, "humidity"] = np.nan
        df_eng = engineer_features(df)
        assert len(df_eng) == len(df)
        assert not df_eng["temp_humidity_index"].isna().any()


class TestModelArtifacts:
    @pytest.fixture(scope="class")
    def model_path(self):
        path = settings.model_path
        if not path.exists():
            pytest.skip("Model not trained yet — run `python src/train.py` first.")
        return path

    def test_model_loads(self, model_path):
        model = joblib.load(model_path)
        assert hasattr(model, "predict_proba")

    def test_metadata_exists(self):
        path = settings.metadata_path
        if not path.exists():
            pytest.skip("Metadata not generated yet.")
        with open(path) as f:
            meta = json.load(f)
        assert "best_model" in meta
        assert len(meta["classes"]) == len(CROP_PROFILES)
        assert meta["metrics"]["f1_macro"] > 0.5


class TestAPI:
    def test_health(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_predict_valid_input(self):
        resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert resp.status_code == 200
        body = resp.json()
        assert body["recommended_crop"] in CROP_PROFILES
        assert 0 <= body["confidence"] <= 1
        assert len(body["top_5"]) == 5

    def test_predict_invalid_input(self):
        bad_payload = dict(SAMPLE_PAYLOAD)
        bad_payload["ph"] = 20.0
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422

    def test_predict_batch(self):
        resp = client.post("/predict-batch", json=[SAMPLE_PAYLOAD, SAMPLE_PAYLOAD])
        assert resp.status_code == 200
        assert len(resp.json()["predictions"]) == 2
