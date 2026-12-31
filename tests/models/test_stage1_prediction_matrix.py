import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.models.ensemble.prediction_matrix import (
    STAGE1_COLUMNS,
    TARGET_COLUMN,
    assemble_matrix,
    stage1_predict,
)
from src.models.factories import build_individual_models

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def _data(n=300):
    X, y = make_classification(n_samples=n, n_features=6, n_informative=4, random_state=0)
    X = (X - X.min(0)) / (X.max(0) - X.min(0))
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(6)]), pd.Series(y)


def test_models_train_and_predict_binary():
    X, y = _data()
    models = build_individual_models()
    for m in models.values():
        m.fit(X, y)
    labels, scores, times = stage1_predict(models, X)
    assert list(labels.columns) == ["DT", "LR", "NB", "NN", "SVM"] == STAGE1_COLUMNS
    assert labels.shape == (len(X), 5)
    assert set(np.unique(labels.to_numpy())) <= {0, 1}
    assert ((scores >= 0) & (scores <= 1)).all().all()
    assert set(times) == set(STAGE1_COLUMNS)


def test_matrix_has_five_columns_plus_target():
    X, y = _data()
    models = {k: m.fit(X, y) for k, m in build_individual_models().items()}
    labels, _, _ = stage1_predict(models, X)
    matrix = assemble_matrix(labels, y)
    assert list(matrix.columns) == STAGE1_COLUMNS + [TARGET_COLUMN]
    assert (matrix[TARGET_COLUMN].to_numpy() == y.to_numpy()).all()
    assert matrix.index.equals(X.index)


def test_matrix_rejects_wrong_columns_and_non_binary():
    bad = pd.DataFrame({"DT": [0], "LR": [1]})
    with pytest.raises(ValueError):
        assemble_matrix(bad, [0])
    wrong_vals = pd.DataFrame({c: [2] for c in STAGE1_COLUMNS})
    with pytest.raises(ValueError):
        assemble_matrix(wrong_vals, [0])
