import json

import joblib
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.pipeline.experiment import run_experiment
from src.pipeline.feature_sets import build_feature_sets
from src.pipeline.two_stage import TwoStageConfig

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def _frame(n=400):
    X, y = make_classification(n_samples=n, n_features=8, n_informative=5, class_sep=1.5, random_state=3)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["label"] = y
    return df


def _top_var(X, y, k):
    return list(X.var().sort_values(ascending=False).index[:k])


def test_artifacts_written_with_reproducible_names(tmp_path):
    out = run_experiment(_frame(), "label", {"VAR": _top_var}, _top_var, 4,
                         TwoStageConfig(svm_max_train_samples=100),
                         models_dir=tmp_path / "models", results_dir=tmp_path / "results")
    r, m = tmp_path / "results", tmp_path / "models"
    for f in ("metrics_holdout.csv", "timing_holdout.csv", "feature_sets.json", "best_model_holdout.json",
              "run_config_holdout.json", "prediction_matrix__holdout__FULL.csv",
              "prediction_matrix__holdout__EnFS.csv"):
        assert (r / f).exists(), f
    assert (m / "holdout__EnFS__Ens_MV.joblib").exists() and (m / "holdout__scaler.joblib").exists()
    assert len(out.saved["written"]) > 20
    assert joblib.load(m / "holdout__FULL__DT.joblib") is not None


def test_saved_json_labels_our_decisions(tmp_path):
    run_experiment(_frame(), "label", {"VAR": _top_var}, None, 4, TwoStageConfig(svm_max_train_samples=100),
                   models_dir=tmp_path / "m", results_dir=tmp_path / "r")
    best = json.loads((tmp_path / "r" / "best_model_holdout.json").read_text())
    assert "[OUR DECISION]" in best["selection_rule"]
    cfg = json.loads((tmp_path / "r" / "run_config_holdout.json").read_text())
    assert "2TP/(2TP+FP+FN)" in cfg["f1_definition"]
    fs = json.loads((tmp_path / "r" / "feature_sets.json").read_text())
    assert set(fs) == {"FULL", "VAR"} and len(fs["VAR"]) == 4


def test_best_model_selected_on_validation_rows(tmp_path):
    out = run_experiment(_frame(), "label", {"VAR": _top_var}, _top_var, 4, TwoStageConfig(svm_max_train_samples=100))
    val = out.metrics[out.metrics.eval_set == "val30"]
    assert out.best_overall["f1"] == val["f1"].max()


def test_only_feature_sets_filter_skips_unused_selectors():
    called = []

    def tracked(X, y, k):
        called.append(1)
        return list(X.columns[:k])

    out = run_experiment(_frame(), "label", {"A": tracked, "B": tracked}, tracked, 3,
                         TwoStageConfig(svm_max_train_samples=100), only_feature_sets=["FULL", "A"])
    assert set(out.feature_sets) == {"FULL", "A"} and len(called) == 1


@pytest.mark.parametrize("bad", [[], ["f0", "f0"], ["nope"]])
def test_feature_set_validation(bad):
    df = _frame()
    X, y = df.drop(columns="label"), df["label"]
    with pytest.raises(ValueError):
        build_feature_sets(X, y, {"X": lambda a, b, k: bad}, None, 3, include_full=False)
