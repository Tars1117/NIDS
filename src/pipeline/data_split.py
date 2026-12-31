"""Train/test split and train-only scaling.

[PAPER]        CICIDS2017 has no official split; the paper splits 75/25 (Sec. IV-B) and
               scales with MinMax (Sec. IV-B).
[OUR DECISION] Stratified split, random_state=42. The scaler is FITTED ON TRAINING DATA
               ONLY and then applied to the test set, so test values may fall outside [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scaler: MinMaxScaler | None
    train_index: pd.Index
    test_index: pd.Index


def split_and_scale(
    df: pd.DataFrame,
    label_col: str,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
    scale: bool = True,
    drop_cols: Sequence[str] = (),
) -> SplitData:
    if label_col not in df.columns:
        raise KeyError(label_col)

    y = df[label_col]

    if not set(y.unique()) <= {0, 1}:
        raise ValueError("Label must be binary 0 (benign) / 1 (attack)")

    X = df.drop(
        columns=[label_col, *drop_cols],
        errors="ignore",
    )

    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    scaler = None

    if scale:
        scaler = MinMaxScaler().fit(X_tr)

        X_tr = pd.DataFrame(
            scaler.transform(X_tr),
            index=X_tr.index,
            columns=X_tr.columns,
        )

        X_te = pd.DataFrame(
            scaler.transform(X_te),
            index=X_te.index,
            columns=X_te.columns,
        )

    return SplitData(
        X_tr,
        X_te,
        y_tr,
        y_te,
        scaler,
        X_tr.index,
        X_te.index,
    )