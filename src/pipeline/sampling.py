"""Deterministic stratified subsampling (used for expensive models and pilot runs)."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_subsample(X: pd.DataFrame, y, n: int | None, random_state: int = 42):
    """Return a stratified subsample of exactly ``n`` rows (class proportions preserved,
    fixed random_state). ``n=None`` or ``n >= len(X)`` returns the inputs unchanged.
    Never modifies the inputs."""
    if n is None or n >= len(X):
        return X, y
    y_arr = pd.Series(y).to_numpy()
    n_classes = len(set(y_arr.tolist()))
    if n < n_classes:
        raise ValueError(f"n={n} is smaller than the number of classes ({n_classes})")
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=int(n), stratify=y_arr, random_state=random_state
    )
    return X_sub, y_sub


def stratified_subsample_frame(df: pd.DataFrame, label_col: str, n: int | None, random_state: int = 42):
    X_sub, y_sub = stratified_subsample(df.drop(columns=[label_col]), df[label_col], n, random_state)
    out = X_sub.copy()
    out[label_col] = y_sub
    return out
