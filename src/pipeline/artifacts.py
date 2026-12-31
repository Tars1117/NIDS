"""Save models, scaler, selected features, prediction matrices, metrics and configuration.

Reproducible filenames:
  models/{mode}__{feature_set}__{model}.joblib      models/{mode}__scaler.joblib
  results/metrics_{mode}.csv     results/timing_{mode}.csv
  results/feature_sets.json      results/best_model_{mode}.json
  results/prediction_matrix__{mode}__{feature_set}.csv
  results/run_config_{mode}.json
"""
from __future__ import annotations

import json
import platform
import re
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd
import sklearn


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))


def save_run(results: dict, feature_sets: dict, metrics: pd.DataFrame, best_overall, best_per_set: dict,
             cfg, scaler, models_dir, results_dir, extra: dict | None = None) -> dict:
    models_dir, results_dir = Path(models_dir), Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg.mode
    written = []

    for fs, res in results.items():
        for name, model in {**res.stage1_models, **res.stage2_models}.items():
            p = models_dir / f"{mode}__{_safe(fs)}__{_safe(name)}.joblib"
            joblib.dump(model, p)
            written.append(p)
        p = results_dir / f"prediction_matrix__{mode}__{_safe(fs)}.csv"
        res.matrix.to_csv(p, index_label="row_id")
        written.append(p)
        if res.matrix_test is not None:
            p = results_dir / f"prediction_matrix_test__{mode}__{_safe(fs)}.csv"
            res.matrix_test.to_csv(p, index_label="row_id")
            written.append(p)
    if scaler is not None:
        p = models_dir / f"{mode}__scaler.joblib"
        joblib.dump(scaler, p)
        written.append(p)

    p = results_dir / f"metrics_{mode}.csv"
    metrics.to_csv(p, index=False)
    written.append(p)
    timing_cols = ["feature_set", "mode", "stage", "model", "eval_set", "n_train", "n_eval",
                   "train_time_s", "cumulative_train_time_s", "predict_time_s"]
    p = results_dir / f"timing_{mode}.csv"
    metrics[timing_cols].to_csv(p, index=False)
    written.append(p)

    p = results_dir / "feature_sets.json"
    p.write_text(json.dumps({k: list(v) for k, v in feature_sets.items()}, indent=2))
    written.append(p)

    best = {"selection_rule": "[OUR DECISION] highest F1, then lower FPR, then lower training time (not from the paper)",
            "selected_on": "val30 rows (same 30% matrix rows for all models)",
            "overall": json.loads(best_overall.to_json()),
            "per_feature_set": {k: json.loads(v.to_json()) for k, v in best_per_set.items()}}
    p = results_dir / f"best_model_{mode}.json"
    p.write_text(json.dumps(best, indent=2))
    written.append(p)

    config = {"two_stage_config": asdict(cfg), "sklearn": sklearn.__version__, "python": platform.python_version(),
              "f1_definition": "2TP/(2TP+FP+FN) [OUR DECISION]; paper's printed formula not used",
              **(extra or {})}
    p = results_dir / f"run_config_{mode}.json"
    p.write_text(json.dumps(config, indent=2, default=str))
    written.append(p)
    return {"written": [str(w) for w in written]}
