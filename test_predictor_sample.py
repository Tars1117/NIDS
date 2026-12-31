import numpy as np
import pandas as pd
from pathlib import Path
from src.pipeline.predictor import CICIDS2017Predictor

csv_path = Path("data/raw/cicids2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

if not csv_path.exists():
    files = sorted(Path("data/raw/cicids2017").glob("*.csv"))
    if not files:
        raise FileNotFoundError("No CICIDS2017 CSV files found.")
    csv_path = files[0]

print("Reading:", csv_path.name)

df = pd.read_csv(csv_path, nrows=2000, low_memory=False)
df.columns = df.columns.astype(str).str.strip()

# Keep labels only for checking predictions; the predictor ignores them.
labels = df["Label"].astype(str).str.strip() if "Label" in df.columns else None

# Match the project's basic cleaning: remove infinite and missing values.
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

if df.empty:
    raise ValueError("No valid rows remain in this sample.")

# Keep a small sample for this first inference test.
sample = df.head(10).copy()
actual = (
    labels.loc[df.index].head(10).reset_index(drop=True)
    if labels is not None
    else None
)

predictor = CICIDS2017Predictor()
predictions = predictor.predict(sample)

print("\nPrediction results:")
print(predictions.to_string(index=False))

if actual is not None:
    print("\nActual labels for reference:")
    print(actual.to_string(index=False))

print("\nRows predicted:", len(predictions))
print("Prediction counts:")
print(predictions["prediction"].value_counts().to_string())
