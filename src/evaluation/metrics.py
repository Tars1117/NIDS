"""Central evaluation module.

[OUR DECISION] F1 = 2TP / (2TP + FP + FN), the harmonic mean of precision and recall.
               The paper's printed formula (2TP/(2TN+FP+FN)) conflicts with its own
               "harmonic average" description and with its Table VIII numbers
               (RI-6); it is NOT reproduced here.
FPR = FP / (FP + TN).
[OUR DECISION] Division by zero returns ``zero_division`` (default 0.0), as in sklearn.
ROC-AUC uses positive-class scores when given; otherwise hard labels (recorded in
``auc_source``). The paper does not say which it used (RI-6, unresolved).
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def safe_div(num: float, den: float, zero_division: float = 0.0) -> float:
    return float(num) / float(den) if den else float(zero_division)


def confusion_counts(y_true, y_pred) -> dict:
    """Return tn, fp, fn, tp with 0 = benign, 1 = attack (works if a class is absent)."""
    tn, fp, fn, tp = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def compute_metrics(y_true, y_pred, y_score=None, zero_division: float = 0.0) -> dict:
    c = confusion_counts(y_true, y_pred)
    tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
    total = tn + fp + fn + tp
    precision = safe_div(tp, tp + fp, zero_division)
    recall = safe_div(tp, tp + fn, zero_division)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn, zero_division)
    fpr = safe_div(fp, fp + tn, zero_division)
    accuracy = safe_div(tp + tn, total, zero_division)

    y_true_arr = np.asarray(y_true)
    if len(np.unique(y_true_arr)) < 2:
        auc, source = float("nan"), "undefined_single_class"
    elif y_score is not None and not np.isnan(np.asarray(y_score, dtype=float)).any():
        auc, source = float(roc_auc_score(y_true_arr, np.asarray(y_score, dtype=float))), "scores"
    else:
        auc, source = float(roc_auc_score(y_true_arr, np.asarray(y_pred))), "hard_labels"

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "roc_auc": auc,
        "auc_source": source,
        **c,
    }


def fit_timed(model, X, y) -> float:
    """Fit ``model`` and return the wall-clock training time in seconds."""
    t0 = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - t0


def predict_with_scores(model, X):
    """Return (labels, positive-class scores or None, predict_time_s)."""
    t0 = time.perf_counter()
    labels = np.asarray(model.predict(X)).astype(int)
    elapsed = time.perf_counter() - t0
    scores = np.asarray(model.predict_proba(X))[:, 1] if hasattr(model, "predict_proba") else None
    return labels, scores, elapsed
