import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.models.ensemble.prediction_matrix import STAGE1_COLUMNS, TARGET_COLUMN
from src.pipeline.data_split import split_and_scale
from src.pipeline.two_stage import EVAL_TEST, EVAL_VAL, TwoStageConfig, run_two_stage

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def _frame(n=600, seed=0):
    X, y = make_classification(n_samples=n, n_features=8, n_informative=5, class_sep=1.5, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["label"] = y
    return df


@pytest.fixture(scope="module")
def split():
    return split_and_scale(_frame(), "label", test_size=0.25, random_state=42)


@pytest.fixture(scope="module")
def holdout(split):
    return run_two_stage(split.X_train, split.y_train, split.X_test, split.y_test,
                         ["f0", "f1", "f2", "f3", "f4"], "T", TwoStageConfig(mode="holdout", svm_max_train_samples=150))


@pytest.fixture(scope="module")
def paper(split):
    return run_two_stage(split.X_train, split.y_train, split.X_test, split.y_test,
                         ["f0", "f1", "f2", "f3", "f4"], "T", TwoStageConfig(mode="paper"))


def test_holdout_evaluates_all_11_models_on_val_and_test(holdout):
    m = holdout.metrics
    assert len(m[m.eval_set == EVAL_VAL]) == 11
    assert len(m[m.eval_set == EVAL_TEST]) == 11
    assert set(m.model) == {"DT", "LR", "NB", "NN", "SVM", "Ens_LR", "Ens_DT", "Ens_NB", "Ens_NN", "Ens_SVM", "Ens_MV"}
    assert (m[m.eval_set == EVAL_TEST].n_eval == 150).all()


def test_paper_mode_follows_alg1_evaluation(paper):
    m = paper.metrics
    assert len(m[(m.eval_set == EVAL_TEST) & (m.stage == "individual")]) == 5   # full test set
    assert len(m[(m.eval_set == EVAL_TEST) & (m.stage == "ensemble")]) == 0
    assert len(m[(m.eval_set == EVAL_VAL) & (m.stage == "ensemble")]) == 6      # 30% matrix split
    assert (m[(m.eval_set == EVAL_VAL)].n_eval == 45).all()                     # 30% of 150 test rows


@pytest.mark.parametrize("fixture", ["holdout", "paper"])
def test_matrix_shape_split_and_stratification(fixture, request):
    r = request.getfixturevalue(fixture)
    mx = r.matrix
    assert list(mx.columns) == STAGE1_COLUMNS + [TARGET_COLUMN, "split"]
    n_val = (mx.split == "stage2_val").sum()
    assert n_val == r.meta["stage2_val_rows"] and abs(n_val / len(mx) - 0.30) < 0.02
    # stratified: class ratio similar in the 70% and the 30%
    tr, va = mx[mx.split == "stage2_train"], mx[mx.split == "stage2_val"]
    assert abs(tr[TARGET_COLUMN].mean() - va[TARGET_COLUMN].mean()) < 0.05


def test_metrics_are_valid(holdout):
    m = holdout.metrics
    for col in ("accuracy", "precision", "recall", "f1", "fpr", "roc_auc"):
        assert m[col].between(0, 1).all(), col
    assert (m.train_time_s >= 0).all()
    mv = m[m.model == "Ens_MV"]
    assert (mv.auc_source == "hard_labels").all()


def test_ensemble_cumulative_time_includes_stage1(holdout):
    m = holdout.metrics
    ens = m[(m.stage == "ensemble") & (m.eval_set == EVAL_VAL)]
    assert (ens.cumulative_train_time_s >= ens.train_time_s).all()


def test_svm_subsample_cap_recorded(holdout):
    assert holdout.meta["stage1"]["SVM"]["n_train"] == 150
    assert holdout.meta["stage1"]["DT"]["n_train"] > 150


def test_deterministic(split):
    cfg = TwoStageConfig(mode="holdout", svm_max_train_samples=150)
    a = run_two_stage(split.X_train, split.y_train, split.X_test, split.y_test, ["f0", "f1", "f2"], "T", cfg)
    b = run_two_stage(split.X_train, split.y_train, split.X_test, split.y_test, ["f0", "f1", "f2"], "T", cfg)
    cols = ["model", "eval_set", "f1", "fpr", "accuracy"]
    pd.testing.assert_frame_equal(a.metrics[cols], b.metrics[cols])


def test_invalid_mode_rejected(split):
    with pytest.raises(ValueError):
        run_two_stage(split.X_train, split.y_train, split.X_test, split.y_test, ["f0"], "T", TwoStageConfig(mode="x"))
