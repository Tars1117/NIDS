
"""Integration test for the running API and real CICIDS2017 model."""

import json
import os
from pathlib import Path
import urllib.error
import urllib.request

import joblib
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = (
    ROOT
    / "data"
    / "raw"
    / "cicids2017"
    / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)
SCALER_PATH = (
    ROOT / "models" / "experiment_200k" / "holdout__scaler.joblib"
)
API_URL = os.getenv(
    "NIDS_API_URL",
    "http://127.0.0.1:8000",
)


def get_json(url, payload=None):
    """Send an HTTP request and return its status and JSON response."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}

    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="GET" if data is None else "POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture(scope="module")
def real_record():
    """Build one genuine finite feature record without reading the full CSV."""
    if not CSV_PATH.is_file():
        pytest.fail(f"CICIDS2017 CSV not found: {CSV_PATH}")

    if not SCALER_PATH.is_file():
        pytest.fail(f"Saved scaler not found: {SCALER_PATH}")

    scaler = joblib.load(SCALER_PATH)
    feature_names = list(scaler.feature_names_in_)

    sample = pd.read_csv(CSV_PATH, nrows=2000, low_memory=False)
    sample.columns = sample.columns.astype(str).str.strip()

    missing = [name for name in feature_names if name not in sample.columns]
    if missing:
        pytest.fail(f"Dataset is missing required features: {missing}")

    features = sample.loc[:, feature_names].apply(
        pd.to_numeric, errors="coerce"
    )
    features = features.replace([np.inf, -np.inf], np.nan).dropna()

    if features.empty:
        pytest.fail("No valid feature rows found in the dataset sample.")

    return features.iloc[0].to_dict()


def test_real_api_health():
    status, body = get_json(f"{API_URL}/health")

    assert status == 200
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_real_model_predicts_dataset_record(real_record):
    status, body = get_json(
        f"{API_URL}/predict",
        {"records": [{"features": real_record}]},
    )

    assert status == 200
    assert body["count"] == 1
    assert len(body["predictions"]) == 1

    prediction = body["predictions"][0]

    assert prediction["prediction_binary"] in (0, 1)
    assert prediction["prediction"] in ("Benign", "Attack")

    probability = prediction.get("attack_probability")
    if probability is not None:
        assert 0.0 <= probability <= 1.0

    for model_name in ("DT", "LR", "NB", "NN", "SVM"):
        assert prediction[f"{model_name}_prediction"] in (0, 1)
