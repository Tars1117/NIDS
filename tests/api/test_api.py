
"""Automated tests for the Network Intrusion Detection API."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api


@pytest.fixture
def client(monkeypatch):
    """Provide a test client without starting the model-loading lifespan."""
    monkeypatch.setattr(api, "predictor", None)

    test_client = TestClient(api.app)
    yield test_client
    test_client.close()


@pytest.fixture
def fake_predictor(monkeypatch):
    """Install a lightweight fake predictor for endpoint tests."""

    class FakePredictor:
        def predict(self, frame):
            return pd.DataFrame(
                {
                    "prediction_binary": np.zeros(len(frame), dtype=int),
                    "prediction": ["Benign"] * len(frame),
                    "attack_probability": [0.001] * len(frame),
                    "DT_prediction": np.zeros(len(frame), dtype=int),
                    "LR_prediction": np.zeros(len(frame), dtype=int),
                    "NB_prediction": np.zeros(len(frame), dtype=int),
                    "NN_prediction": np.zeros(len(frame), dtype=int),
                    "SVM_prediction": np.zeros(len(frame), dtype=int),
                },
                index=frame.index,
            )

    monkeypatch.setattr(api, "predictor", FakePredictor())


def valid_record():
    """Return a minimal numeric record for mocked endpoint tests."""
    return {
        "Destination Port": 80,
        "Flow Duration": 1000,
        "Total Fwd Packets": 2,
    }


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "Network Intrusion Detection API"
    assert response.json()["docs"] == "/docs"
    assert response.json()["health"] == "/health"


def test_health_reports_model_not_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "not_ready",
        "model_loaded": False,
    }


def test_health_reports_model_loaded(client, fake_predictor):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
    }


def test_predict_returns_503_when_model_not_loaded(client):
    response = client.post(
        "/predict",
        json={"records": [{"features": valid_record()}]},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Prediction model is not loaded."


def test_predict_single_record(client, fake_predictor):
    response = client.post(
        "/predict",
        json={"records": [{"features": valid_record()}]},
    )

    assert response.status_code == 200
    body = response.json()

    assert body["count"] == 1
    assert len(body["predictions"]) == 1

    result = body["predictions"][0]
    assert result["prediction_binary"] == 0
    assert result["prediction"] == "Benign"
    assert result["attack_probability"] == pytest.approx(0.001)
    assert result["DT_prediction"] == 0
    assert result["LR_prediction"] == 0
    assert result["NB_prediction"] == 0
    assert result["NN_prediction"] == 0
    assert result["SVM_prediction"] == 0


def test_predict_batch_of_records(client, fake_predictor):
    records = [
        {"features": valid_record()},
        {"features": {**valid_record(), "Destination Port": 443}},
        {"features": {**valid_record(), "Destination Port": 22}},
    ]

    response = client.post("/predict", json={"records": records})

    assert response.status_code == 200
    assert response.json()["count"] == 3
    assert len(response.json()["predictions"]) == 3


def test_predict_rejects_empty_batch(client, fake_predictor):
    response = client.post("/predict", json={"records": []})

    assert response.status_code == 422


def test_predict_rejects_more_than_1000_records(client, fake_predictor):
    records = [
        {"features": valid_record()}
        for _ in range(1001)
    ]

    response = client.post("/predict", json={"records": records})

    assert response.status_code == 422


def test_predict_rejects_missing_features(client, fake_predictor):
    # The request schema accepts dictionaries, but the real predictor
    # requires all feature columns. This fake reproduces that validation.
    class MissingFeaturePredictor:
        def predict(self, frame):
            if "Flow Duration" not in frame.columns:
                raise ValueError("Missing required feature: Flow Duration")
            return pd.DataFrame(
                {
                    "prediction_binary": [0] * len(frame),
                    "prediction": ["Benign"] * len(frame),
                },
                index=frame.index,
            )

    from src.api import main as api_module

    api_module.predictor = MissingFeaturePredictor()
    response = client.post(
        "/predict",
        json={"records": [{"features": {"Destination Port": 80}}]},
    )

    assert response.status_code == 422
    assert "Flow Duration" in response.json()["detail"]


def test_predict_rejects_non_numeric_feature(client, fake_predictor):
    response = client.post(
        "/predict",
        json={
            "records": [
                {"features": {"Destination Port": "not-a-number"}}
            ]
        },
    )

    assert response.status_code == 422


def test_predict_handles_prediction_error(client, monkeypatch):
    class BrokenPredictor:
        def predict(self, frame):
            raise RuntimeError("simulated internal failure")

    monkeypatch.setattr(api, "predictor", BrokenPredictor())

    response = client.post(
        "/predict",
        json={"records": [{"features": valid_record()}]},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Prediction failed due to an internal server error."
    )
