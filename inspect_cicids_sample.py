"""
inspect_cicids_sample.py

TEMPORARY, READ-ONLY diagnostic script.
Inspects a small sample of one CICIDS2017 raw file to determine its
actual structure before writing any preprocessing code.

Does NOT modify, clean, drop, or save anything.
"""

import pandas as pd

FILE_PATH = r"data\raw\cicids2017\Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
SAMPLE_ROWS = 10

print("=" * 70)
print("1. FILE PATH")
print("=" * 70)
print(FILE_PATH)

# Read only a small sample - does not load the full 52MB file
df = pd.read_csv(FILE_PATH, nrows=SAMPLE_ROWS)

print()
print("=" * 70)
print("2. NUMBER OF COLUMNS")
print("=" * 70)
print(len(df.columns))

print()
print("=" * 70)
print("3. EXACT COLUMN NAMES (raw, whitespace preserved)")
print("=" * 70)
for i, col in enumerate(df.columns):
    print(f"[{i}] repr={col!r}")

print()
print("=" * 70)
print("4. COLUMNS WITH LEADING/TRAILING WHITESPACE")
print("=" * 70)
whitespace_cols = [col for col in df.columns if col != col.strip()]
if whitespace_cols:
    for col in whitespace_cols:
        print(f"  Has whitespace: {col!r}")
else:
    print("  None found in this sample's header.")

print()
print("=" * 70)
print("5. LABEL COLUMN (searching for likely candidates)")
print("=" * 70)
label_candidates = [col for col in df.columns if "label" in col.strip().lower()]
print(f"  Candidate column(s): {label_candidates}")

print()
print("=" * 70)
print("6. FIRST 5 SAMPLE ROWS")
print("=" * 70)
print(df.head(5).to_string())

print()
print("=" * 70)
print("7. PANDAS-INFERRED DATA TYPES (all columns)")
print("=" * 70)
print(df.dtypes.to_string())

print()
print("=" * 70)
print("8. NaN VALUES IN SAMPLE")
print("=" * 70)
nan_counts = df.isna().sum()
nan_cols = nan_counts[nan_counts > 0]
if len(nan_cols) > 0:
    print(nan_cols.to_string())
else:
    print("  No NaN values found in this sample.")

print()
print("=" * 70)
print("9. INFINITY VALUES IN SAMPLE (numeric columns only)")
print("=" * 70)
numeric_df = df.select_dtypes(include="number")
import numpy as np
inf_mask = numeric_df.isin([np.inf, -np.inf])
inf_counts = inf_mask.sum()
inf_cols = inf_counts[inf_counts > 0]
if len(inf_cols) > 0:
    print(inf_cols.to_string())
else:
    print("  No +inf/-inf values found in this sample.")

print()
print("=" * 70)
print("10. UNIQUE LABEL VALUES IN SAMPLE")
print("=" * 70)
if label_candidates:
    label_col = label_candidates[0]
    print(f"  Using column: {label_col!r}")
    print(df[label_col].unique())
else:
    print("  No label column identified above - cannot report unique values.")

print()
print("=" * 70)
print("11. NUMERIC VS NON-NUMERIC COLUMN COUNT")
print("=" * 70)
numeric_count = len(df.select_dtypes(include="number").columns)
non_numeric_count = len(df.columns) - numeric_count
print(f"  Numeric columns: {numeric_count}")
print(f"  Non-numeric columns: {non_numeric_count}")
non_numeric_names = df.select_dtypes(exclude="number").columns.tolist()
print(f"  Non-numeric column names: {non_numeric_names}")

print()
print("=" * 70)
print("12. RAW HEADER LINE (first line of file, exactly as stored on disk)")
print("=" * 70)
with open(FILE_PATH, "r", encoding="utf-8", errors="replace") as f:
    first_line = f.readline()
print(repr(first_line))

print()
print("=" * 70)
print("INSPECTION COMPLETE - NO FILES WERE MODIFIED")
print("=" * 70)