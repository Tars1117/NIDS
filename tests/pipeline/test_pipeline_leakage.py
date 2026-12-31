import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.pipeline.data_split import split_and_scale
from src.pipeline.experiment import run_experiment
from src.pipeline.feature_sets import build_feature_sets
from src.pipeline.two_stage import TwoStageConfig, run_two_stage

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def _frame(n=500, seed=1):
    X, y = make_classification(n_samples=n, n_features=8, n_informative=5, class_sep=1.5, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["label"] = y
    return df


def test_scaler_is_fitted_on_training_rows_only():
    df = _frame()
    first = split_and_scale(df, "label", random_state=42)
    # plant an extreme value in a TEST row; a train-only scaler must ignore it
    df2 = df.copy()
    df2.loc[first.test_index[0], "f0"] = 1e6
    s = split_and_scale(df2, "label", random_state=42)
    assert s.test_index.equals(first.test_index)
    np.testing.assert_allclose(s.scaler.data_max_, df2.loc[s.train_index].drop(columns="label").max().to_numpy())
    assert s.scaler.data_max_[0] < 1e6
    assert s.X_test["f0"].max() > 1.0          # test values may exceed [0, 1]
    assert s.X_train.max().max() <= 1.0 + 1e-9


def test_feature_selection_receives_training_rows_only():
    df = _frame()
    seen = {}

    def spy(name):
        def fn(X, y, k):
            seen[name] = (X.index, y.index)
            return list(X.columns[:k])
        return fn

    split = split_and_scale(df, "label", random_state=42)
    build_feature_sets(split.X_train, split.y_train, {"A": spy("A")}, spy("EnFS"), k=3)
    for name, (xi, yi) in seen.items():
        assert set(xi) <= set(split.train_index) and set(yi) <= set(split.train_index), name
        assert not set(xi) & set(split.test_index), name


def test_holdout_mode_never_uses_test_rows_for_training():
    s = split_and_scale(_frame(), "label", random_state=42)
    r = run_two_stage(s.X_train, s.y_train, s.X_test, s.y_test, ["f0", "f1", "f2"], "T",
                      TwoStageConfig(mode="holdout", svm_max_train_samples=100))
    info = r.index_info
    test = set(info["test"])
    assert not (set(info["stage1_train"]) & test)
    assert not (set(info["matrix_source"]) & test)
    assert not (set(info["stage2_train"]) & test)
    assert not (set(info["stage1_train"]) & set(info["matrix_source"]))   # stage-2 rows unseen by stage 1
    assert set(info["matrix_source"]) <= set(s.train_index)
    assert r.matrix_test is not None and set(r.matrix_test.index) == test


def test_paper_mode_matrix_comes_from_test_rows_documented_concern():
    s = split_and_scale(_frame(), "label", random_state=42)
    r = run_two_stage(s.X_train, s.y_train, s.X_test, s.y_test, ["f0", "f1", "f2"], "T", TwoStageConfig(mode="paper"))
    assert set(r.index_info["matrix_source"]) == set(s.test_index)
    assert "TEST" in r.meta["leakage_note"]


def test_experiment_runs_feature_selection_after_split_on_train_only():
    df = _frame()
    seen = []

    def sel(X, y, k):
        seen.append(set(X.index))
        return list(X.columns[:k])

    out = run_experiment(df, "label", {"M": sel}, sel, 3, TwoStageConfig(svm_max_train_samples=100))
    assert all(ix <= set(out.split.train_index) for ix in seen)
    assert set(out.feature_sets) == {"FULL", "M", "EnFS"}
