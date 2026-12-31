"""Stage-1 prediction matrix.

[PAPER] Sec. IV-D, Alg. 1: five stage-1 prediction columns (one per individual classifier)
        with the actual label appended.
[INFERENCE] Entries are hard 0/1 labels.
[OUR DECISION] Column order is DT | LR | NB | NN | SVM; the target column is ``y_true``.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.models.factories import INDIVIDUAL_ORDER

STAGE1_COLUMNS = list(INDIVIDUAL_ORDER)
TARGET_COLUMN = "y_true"


def stage1_predict(models: dict, X: pd.DataFrame):
    """Predict with every fitted stage-1 model.

    Returns (labels, scores, predict_times). ``labels`` holds hard 0/1 predictions in
    STAGE1_COLUMNS order; ``scores`` holds positive-class probabilities (used only for
    ROC-AUC, never for voting); ``predict_times`` maps model -> seconds.
    """
    labels, scores, times = {}, {}, {}
    for name in STAGE1_COLUMNS:
        model = models[name]
        t0 = time.perf_counter()
        labels[name] = np.asarray(model.predict(X)).astype(int)
        times[name] = time.perf_counter() - t0
        scores[name] = np.asarray(model.predict_proba(X))[:, 1] if hasattr(model, "predict_proba") else np.nan
    return (
        pd.DataFrame(labels, index=X.index, columns=STAGE1_COLUMNS),
        pd.DataFrame(scores, index=X.index, columns=STAGE1_COLUMNS),
        times,
    )


def assemble_matrix(labels: pd.DataFrame, y) -> pd.DataFrame:
    """Append the actual label to the five stage-1 prediction columns."""
    if list(labels.columns) != STAGE1_COLUMNS:
        raise ValueError(f"Expected columns {STAGE1_COLUMNS}, got {list(labels.columns)}")
    if not np.isin(labels.to_numpy(), (0, 1)).all():
        raise ValueError("Prediction matrix must contain only 0/1 labels")
    y = pd.Series(np.asarray(y), index=labels.index, name=TARGET_COLUMN)
    out = labels.copy()
    out[TARGET_COLUMN] = y.astype(int)
    return out
