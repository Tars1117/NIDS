"""End-to-end experiment: split -> train-only scaling -> train-only feature selection ->
two-stage models -> evaluation -> best-model selection -> artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from src.evaluation.selection import select_best
from src.pipeline.artifacts import save_run
from src.pipeline.data_split import SplitData, split_and_scale
from src.pipeline.feature_sets import build_feature_sets
from src.pipeline.sampling import stratified_subsample_frame
from src.pipeline.two_stage import (
    EVAL_VAL,
    TwoStageConfig,
    combine_metrics,
    run_all_feature_sets,
)


@dataclass
class ExperimentOutput:
    split: SplitData
    feature_sets: dict
    results: dict
    metrics: pd.DataFrame
    best_overall: pd.Series
    best_per_set: dict
    saved: dict | None


def run_experiment(
    df,
    label_col,
    selectors,
    enfs,
    k,
    cfg: TwoStageConfig | None = None,
    *,
    test_size=0.25,
    scale=True,
    include_full=True,
    only_feature_sets=None,
    max_rows=None,
    models_dir=None,
    results_dir=None,
    round_decimals=None,
    drop_cols: Sequence[str] = (),
) -> ExperimentOutput:
    cfg = cfg or TwoStageConfig()

    if max_rows:
        df = stratified_subsample_frame(
            df,
            label_col,
            max_rows,
            cfg.random_state,
        )

    split = split_and_scale(
        df,
        label_col,
        test_size=test_size,
        random_state=cfg.random_state,
        scale=scale,
        drop_cols=drop_cols,
    )

    if only_feature_sets:
        wanted = set(only_feature_sets)
        selectors = {
            n: f for n, f in selectors.items()
            if n in wanted
        }
        include_full = include_full and "FULL" in wanted
        enfs = enfs if "EnFS" in wanted else None

    # Feature selection sees TRAINING data only.
    feature_sets = build_feature_sets(
        split.X_train,
        split.y_train,
        selectors,
        enfs,
        k,
        include_full,
    )

    results = run_all_feature_sets(
        split.X_train,
        split.y_train,
        split.X_test,
        split.y_test,
        feature_sets,
        cfg,
    )

    metrics = combine_metrics(results)

    val = metrics[metrics["eval_set"] == EVAL_VAL]

    best_overall = select_best(
        val,
        round_decimals=round_decimals,
    )

    best_per_set = {
        fs: select_best(
            val[val["feature_set"] == fs],
            round_decimals=round_decimals,
        )
        for fs in results
    }

    saved = None

    if models_dir and results_dir:
        saved = save_run(
            results,
            feature_sets,
            metrics,
            best_overall,
            best_per_set,
            cfg,
            split.scaler,
            models_dir,
            results_dir,
            extra={
                "k": k,
                "test_size": test_size,
                "max_rows": max_rows,
                "scale": scale,
            },
        )

    return ExperimentOutput(
        split,
        feature_sets,
        results,
        metrics,
        best_overall,
        best_per_set,
        saved,
    )