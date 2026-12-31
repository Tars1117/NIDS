import numpy as np
import pandas as pd
import pytest

from src.models.ensemble.ensemble_models import build_stage2_models
from src.models.ensemble.majority_voting import MajorityVoteClassifier


def test_unweighted_hard_majority():
    X = np.array([[1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]])
    clf = MajorityVoteClassifier().fit(X)
    assert clf.predict(X).tolist() == [1, 0, 1, 1, 0]


def test_accepts_dataframe_and_ignores_y():
    df = pd.DataFrame({"DT": [1, 0], "LR": [1, 0], "NB": [0, 0], "NN": [1, 1], "SVM": [0, 0]})
    assert MajorityVoteClassifier().fit(df, y=[1, 0]).predict(df).tolist() == [1, 0]


def test_even_columns_rejected_no_tie_rule_invented():
    with pytest.raises(ValueError, match="odd"):
        MajorityVoteClassifier().fit(np.zeros((3, 4)))


def test_non_binary_values_rejected():
    with pytest.raises(ValueError, match="0/1"):
        MajorityVoteClassifier().fit(np.array([[0.2, 1, 0]]))


def test_predict_requires_same_column_count():
    clf = MajorityVoteClassifier().fit(np.zeros((2, 5)))
    with pytest.raises(ValueError):
        clf.predict(np.zeros((2, 3)))


def test_no_probability_voting_exposed():
    assert not hasattr(MajorityVoteClassifier(), "predict_proba")


def test_stage2_registry_contains_mv():
    assert isinstance(build_stage2_models()["Ens_MV"], MajorityVoteClassifier)
