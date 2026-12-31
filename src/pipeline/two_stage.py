"""Two-stage architecture of Das et al. (stage-1 individual classifiers -> prediction matrix
-> stage-2 ensemble classifiers), with a configurable matrix source.

Modes
-----
"holdout" (default, [OUR DECISION]):
    The prediction matrix is built from a stratified held-out part (meta_fraction) of the
    TRAINING data that the stage-1 models were not trained on. The test set is never used
    to train anything. All 11 models are evaluated on the same untouched test set, and also
    on the same 30% matrix-validation rows (used for best-model selection).
    This is a DEVIATION from the paper, chosen because the project rule is that test labels
    must not influence training.
"paper" (paper-faithful, RI-5):
    Stage-1 models are trained on the training data; the matrix rows are the stage-1
    predictions on the TEST set plus the test labels; the matrix is split 70/30 and the
    ensembles are trained on 70% / evaluated on 30%. Individual models are evaluated on the
    full test set. CONCERN (recorded, not "fixed"): stage-2 models are trained on test-derived
    rows, and individual vs ensemble results use different evaluation rows.

In both modes the 70/30 matrix split is stratified with random_state (default 42), and every
model is also scored on the same 30% rows ("val30") so individual and ensemble results are
comparable there.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.evaluation.metrics import compute_metrics, fit_timed, predict_with_scores
from src.models.ensemble.ensemble_models import ENSEMBLE_ORDER, build_stage2_models
from src.models.ensemble.prediction_matrix import (
    STAGE1_COLUMNS,
    TARGET_COLUMN,
    assemble_matrix,
    stage1_predict,
)
from src.models.factories import INDIVIDUAL_ORDER, build_individual_models
from src.pipeline.sampling import stratified_subsample

MODES = ("holdout", "paper")
EVAL_VAL = "val30"
EVAL_TEST = "test_full"


@dataclass(frozen=True)
class TwoStageConfig:
    mode: str = "holdout"
    random_state: int = 42
    matrix_test_size: float = 0.30       # [PAPER] 70/30; [OUR DECISION] stratified, seed 42
    meta_fraction: float = 0.30          # holdout mode only [OUR DECISION]
    svm_max_train_samples: int | None = 20_000  # [OUR DECISION] stratified cap, expensive model
    nn_max_train_samples: int | None = None     # [OUR DECISION] no cap unless set


@dataclass
class TwoStageResult:
    feature_set: str
    features: list
    mode: str
    metrics: pd.DataFrame
    stage1_models: dict
    stage2_models: dict
    matrix: pd.DataFrame
    matrix_test: pd.DataFrame | None
    index_info: dict
    meta: dict


def _row(common: dict, **kw) -> dict:
    return {**common, **kw}


def run_two_stage(
    X_train: pd.DataFrame,
    y_train,
    X_test: pd.DataFrame,
    y_test,
    features,
    feature_set_name: str,
    cfg: TwoStageConfig | None = None,
) -> TwoStageResult:
    cfg = cfg or TwoStageConfig()
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cols = list(features)
    Xtr, Xte = X_train[cols], X_test[cols]
    ytr = pd.Series(np.asarray(y_train), index=Xtr.index)
    yte = pd.Series(np.asarray(y_test), index=Xte.index)

    # ---- data used by stage 1 and the source of the prediction matrix
    if cfg.mode == "holdout":
        s1_X, src_X, s1_y, src_y = train_test_split(
            Xtr, ytr, test_size=cfg.meta_fraction, stratify=ytr, random_state=cfg.random_state
        )
    else:  # paper
        s1_X, s1_y, src_X, src_y = Xtr, ytr, Xte, yte

    # ---- stage 1
    stage1 = build_individual_models()
    caps = {"SVM": cfg.svm_max_train_samples, "NN": cfg.nn_max_train_samples}
    s1_info = {}
    for name, model in stage1.items():
        Xs, ys = stratified_subsample(s1_X, s1_y, caps.get(name), cfg.random_state)
        s1_info[name] = {"train_time_s": fit_timed(model, Xs, ys), "n_train": len(Xs)}
    s1_total_time = sum(v["train_time_s"] for v in s1_info.values())

    # ---- prediction matrix (source rows) and stratified 70/30 split
    labels, scores, ptimes = stage1_predict(stage1, src_X)
    matrix = assemble_matrix(labels, src_y)
    pos = np.arange(len(matrix))
    idx_tr, idx_val = train_test_split(
        pos, test_size=cfg.matrix_test_size, stratify=src_y.to_numpy(), random_state=cfg.random_state
    )
    m_tr, m_val = matrix.iloc[idx_tr], matrix.iloc[idx_val]

    # ---- stage 2
    stage2 = build_stage2_models()
    s2_info = {}
    for name, model in stage2.items():
        s2_info[name] = {
            "train_time_s": fit_timed(model, m_tr[STAGE1_COLUMNS], m_tr[TARGET_COLUMN]),
            "n_train": len(m_tr),
        }

    common = {"feature_set": feature_set_name, "mode": cfg.mode, "n_features": len(cols)}
    rows = []

    # validation rows ("val30"): every model on the same 30% matrix rows
    y_val = m_val[TARGET_COLUMN].to_numpy()
    for name in INDIVIDUAL_ORDER:
        m = compute_metrics(y_val, labels.iloc[idx_val][name], scores.iloc[idx_val][name])
        rows.append(_row(common, stage="individual", model=name, eval_set=EVAL_VAL, n_eval=len(idx_val),
                         n_train=s1_info[name]["n_train"], train_time_s=s1_info[name]["train_time_s"],
                         cumulative_train_time_s=s1_info[name]["train_time_s"], predict_time_s=np.nan, **m))
    for name in ENSEMBLE_ORDER:
        lab, sc, pt = predict_with_scores(stage2[name], m_val[STAGE1_COLUMNS])
        rows.append(_row(common, stage="ensemble", model=name, eval_set=EVAL_VAL, n_eval=len(idx_val),
                         n_train=s2_info[name]["n_train"], train_time_s=s2_info[name]["train_time_s"],
                         cumulative_train_time_s=s1_total_time + s2_info[name]["train_time_s"],
                         predict_time_s=pt, **compute_metrics(y_val, lab, sc)))

    # full test rows
    matrix_test = None
    if cfg.mode == "holdout":
        t_labels, t_scores, t_ptimes = stage1_predict(stage1, Xte)
        matrix_test = assemble_matrix(t_labels, yte)
    else:
        t_labels, t_scores, t_ptimes = labels, scores, ptimes  # source rows ARE the test rows
    for name in INDIVIDUAL_ORDER:
        rows.append(_row(common, stage="individual", model=name, eval_set=EVAL_TEST, n_eval=len(Xte),
                         n_train=s1_info[name]["n_train"], train_time_s=s1_info[name]["train_time_s"],
                         cumulative_train_time_s=s1_info[name]["train_time_s"], predict_time_s=t_ptimes[name],
                         **compute_metrics(yte.to_numpy(), t_labels[name], t_scores[name])))
    if matrix_test is not None:
        for name in ENSEMBLE_ORDER:
            lab, sc, pt = predict_with_scores(stage2[name], matrix_test[STAGE1_COLUMNS])
            rows.append(_row(common, stage="ensemble", model=name, eval_set=EVAL_TEST, n_eval=len(Xte),
                             n_train=s2_info[name]["n_train"], train_time_s=s2_info[name]["train_time_s"],
                             cumulative_train_time_s=s1_total_time + s2_info[name]["train_time_s"],
                             predict_time_s=pt, **compute_metrics(yte.to_numpy(), lab, sc)))

    split_col = np.full(len(matrix), "stage2_train", dtype=object)
    split_col[idx_val] = "stage2_val"
    matrix_out = matrix.copy()
    matrix_out["split"] = split_col

    note = (
        "holdout: test set never used for training; matrix built from held-out training rows"
        if cfg.mode == "holdout"
        else "paper: matrix rows come from the TEST set; stage-2 models train on test-derived rows"
    )
    return TwoStageResult(
        feature_set=feature_set_name,
        features=cols,
        mode=cfg.mode,
        metrics=pd.DataFrame(rows),
        stage1_models=stage1,
        stage2_models=stage2,
        matrix=matrix_out,
        matrix_test=matrix_test,
        index_info={
            "stage1_train": s1_X.index,
            "matrix_source": src_X.index,
            "test": Xte.index,
            "stage2_train": matrix.index[idx_tr],
            "stage2_val": matrix.index[idx_val],
        },
        meta={
            "stage1": s1_info,
            "stage2": s2_info,
            "matrix_rows": len(matrix),
            "stage2_train_rows": len(idx_tr),
            "stage2_val_rows": len(idx_val),
            "leakage_note": note,
        },
    )


def run_all_feature_sets(X_train, y_train, X_test, y_test, feature_sets: dict, cfg: TwoStageConfig | None = None):
    """Run the two-stage pipeline once per named feature set (FULL, FS methods, EnFS)."""
    return {
        name: run_two_stage(X_train, y_train, X_test, y_test, feats, name, cfg)
        for name, feats in feature_sets.items()
    }


def combine_metrics(results: dict) -> pd.DataFrame:
    return pd.concat([r.metrics for r in results.values()], ignore_index=True)
