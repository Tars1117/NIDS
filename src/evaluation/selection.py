"""Best-model selection.

[OUR DECISION] Rank by (1) highest F1, (2) lower FPR if tied, (3) lower training time if
still tied; the final deterministic tie-break is the model name (alphabetical).
The paper names F1, FPR and training time but gives NO formal ranking rule (RI-6);
this rule is NOT claimed to come from the paper.
"""
from __future__ import annotations

import pandas as pd


def rank_models(
    results: pd.DataFrame,
    *,
    round_decimals: int | None = None,
    time_col: str = "train_time_s",
) -> pd.DataFrame:
    """Return ``results`` sorted best-first. ``round_decimals`` makes ties easier to hit
    (for example 3 to mimic the paper's 3-decimal tables); None compares exact values."""
    df = results.copy()
    f1 = df["f1"].round(round_decimals) if round_decimals is not None else df["f1"]
    fpr = df["fpr"].round(round_decimals) if round_decimals is not None else df["fpr"]
    df["_f1"], df["_fpr"] = f1, fpr
    name_col = "model" if "model" in df.columns else df.columns[0]
    df = df.sort_values(
        by=["_f1", "_fpr", time_col, name_col],
        ascending=[False, True, True, True],
        kind="mergesort",
    ).drop(columns=["_f1", "_fpr"])
    return df.reset_index(drop=True)


def select_best(results: pd.DataFrame, **kwargs) -> pd.Series:
    if results.empty:
        raise ValueError("No results to select from")
    return rank_models(results, **kwargs).iloc[0]
