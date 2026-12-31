"""CLI: python -m src.pipeline.run_cicids2017 --mode holdout --k 20 --max-rows 200000"""
from __future__ import annotations

import argparse

from src.pipeline.adapters import get_feature_selectors, load_cicids2017_frame
from src.pipeline.experiment import run_experiment
from src.pipeline.two_stage import MODES, TwoStageConfig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="holdout")
    ap.add_argument("--k", type=int, default=20)  # [PAPER] k=20 was best "in most cases"
    ap.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="deterministic stratified subsample before splitting",
    )
    ap.add_argument("--svm-cap", type=int, default=20_000)
    ap.add_argument("--nn-cap", type=int, default=None)
    ap.add_argument(
        "--feature-sets",
        default=None,
        help="comma list, e.g. FULL,EnFS,ANOVA",
    )
    ap.add_argument(
    "--balance",
    action="store_true",
    help="balance CICIDS2017 on Label_binary before --max-rows",
)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args(argv)

    df, label_col = load_cicids2017_frame(balance=a.balance)
    selectors, enfs = get_feature_selectors()

    cfg = TwoStageConfig(
        mode=a.mode,
        svm_max_train_samples=a.svm_cap,
        nn_max_train_samples=a.nn_cap,
    )

    only = a.feature_sets.split(",") if a.feature_sets else None

    out = run_experiment(
        df,
        label_col,
        selectors,
        enfs,
        a.k,
        cfg,
        only_feature_sets=only,
        max_rows=a.max_rows,
        models_dir=a.models_dir,
        results_dir=a.results_dir,
        drop_cols=("Label_original",),
    )

    print("Best model (selected on val30 rows):")
    print(
        out.best_overall[
            ["feature_set", "model", "f1", "fpr", "train_time_s"]
        ].to_string()
    )

    print(f"Artifacts: {len(out.saved['written'])} files written")


if __name__ == "__main__":
    main()