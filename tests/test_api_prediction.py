
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import urllib.request
import urllib.error


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = (
    ROOT
    / "data"
    / "raw"
    / "cicids2017"
    / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)
SCALER_PATH = ROOT / "models" / "experiment_200k" / "holdout__scaler.joblib"
API_URL = "http://127.0.0.1:8000/predict"


def main():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {CSV_PATH}")

    scaler = joblib.load(SCALER_PATH)
    feature_names = list(scaler.feature_names_in_)

    # Read only a small sample; do not load the entire CSV.
    sample = pd.read_csv(CSV_PATH, nrows=2000, low_memory=False)
    sample.columns = sample.columns.astype(str).str.strip()

    missing = [name for name in feature_names if name not in sample.columns]
    if missing:
        raise ValueError(f"CSV is missing required features: {missing}")

    X = sample.loc[:, feature_names].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).dropna()

    if X.empty:
        raise ValueError("No valid feature rows found in the sample.")

    # Send one genuine, finite feature row to the running API.
    record = X.iloc[0].to_dict()
    payload = json.dumps({"records": [{"features": record}]}).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
            print("HTTP status:", response.status)
            print(json.dumps(result, indent=2))
    except urllib.error.HTTPError as exc:
        print("API returned HTTP error:", exc.code)
        print(exc.read().decode("utf-8"))
        raise


if __name__ == "__main__":
    main()
