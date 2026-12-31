"""
test_mutual_information.py

Tests for MutualInformationSelector. Uses small, hand-constructed
synthetic data only - no real CICIDS2017 data.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import mutual_info_classif

from src.feature_selection.methods.mutual_information import MutualInformationSelector


@pytest.fixture
def selector():
    return MutualInformationSelector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic dataset with enough rows (40) for mutual_info_classif's
    k-NN-based estimator to behave stably and reproducibly with a fixed
    random_state.

    Constructed so that:
    - 'strong_signal': near-perfectly predicts the class -> high MI
    - 'noise_feature': generated independently of y via a fixed-seed
      RandomState -> low MI

    Ranking is NOT assumed from how values "look" - it is verified
    independently via a direct mutual_info_classif(..., random_state=42)
    call in the ranking test below.
    """
    rng = np.random.RandomState(0)
    n = 40
    y = pd.Series([0] * (n // 2) + [1] * (n // 2))

    strong_signal = np.concatenate([
        rng.normal(loc=0.0, scale=0.05, size=n // 2),
        rng.normal(loc=1.0, scale=0.05, size=n // 2),
    ])
    noise_feature = rng.uniform(0.0, 1.0, size=n)

    X = pd.DataFrame({
        "strong_signal": strong_signal,
        "noise_feature": noise_feature,
    })
    return X, y


MI_RANDOM_STATE = 42


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_mutual_information_selector(selector):
    assert selector is not None


def test_method_name_is_mutual_information(selector):
    assert selector.method_name == "Mutual Information"


def test_select_returns_a_list(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert isinstance(result, list)


def test_select_returns_exactly_k_features(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert len(result) == 1


def test_select_returns_valid_column_names(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert set(result).issubset(set(X.columns))


# ---------------------------------------------------------------------
# k boundary values
# ---------------------------------------------------------------------

def test_select_with_k_equal_1(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert len(result) == 1
    assert result[0] == "strong_signal"


def test_select_with_k_equal_total_columns(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert len(result) == X.shape[1]
    assert set(result) == set(X.columns)


# ---------------------------------------------------------------------
# Ranking correctness - verified against an independent mutual_info_classif
# call using the SAME fixed random_state as the selector
# ---------------------------------------------------------------------

def test_ranking_matches_independent_mutual_info_computation(selector, informative_X_y):
    X, y = informative_X_y

    mi_scores = mutual_info_classif(X, y, random_state=MI_RANDOM_STATE)
    expected_order = [
        X.columns[i]
        for i in sorted(range(len(X.columns)), key=lambda i: -mi_scores[i])
    ]

    result = selector.select(X, y, k=X.shape[1])

    assert result == expected_order


def test_strongly_informative_feature_ranked_above_uninformative(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=2)
    assert result[0] == "strong_signal"
    assert result[1] == "noise_feature"


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------

def test_results_are_deterministic_across_repeated_calls(selector, informative_X_y):
    X, y = informative_X_y
    result_1 = selector.select(X, y, k=2)
    result_2 = selector.select(X, y, k=2)
    assert result_1 == result_2


# ---------------------------------------------------------------------
# Equal/tied MI scores - constructed safely via a duplicated column,
# which produces an EXACTLY identical MI score (same values -> same
# relationship to y), rather than relying on coincidental equality.
# ---------------------------------------------------------------------

def test_equal_mi_scores_preserve_original_column_order(selector, informative_X_y):
    X, y = informative_X_y
    X_with_duplicate = pd.DataFrame({
        "strong_signal": X["strong_signal"],
        "strong_signal_duplicate": X["strong_signal"],  # identical values
        "noise_feature": X["noise_feature"],
    })

    result = selector.select(X_with_duplicate, y, k=3)

    # Both duplicate columns have identical values -> identical MI score
    # -> genuine tie -> resolved by original column order: the first
    # one (index 0) ranks ahead of the second (index 1).
    assert result[0] == "strong_signal"
    assert result[1] == "strong_signal_duplicate"
    assert result[2] == "noise_feature"


# ---------------------------------------------------------------------
# Non-finite scores - mutual_info_classif does not naturally produce
# non-finite output, so this is tested via monkeypatching the sklearn
# call itself (not inventing fake data that coincidentally triggers it).
# This directly verifies the selector's non-finite-handling branch,
# which otherwise has no natural trigger with real, cleaned data.
# ---------------------------------------------------------------------

def test_non_finite_scores_are_ranked_last(selector, informative_X_y, monkeypatch):
    X, y = informative_X_y

    def fake_mutual_info_classif(X_arg, y_arg, random_state=None):
        # First column gets a real finite score; second is forced to NaN
        # to deterministically exercise the non-finite-handling branch.
        return np.array([0.5, np.nan])

    monkeypatch.setattr(
        "src.feature_selection.methods.mutual_information.mutual_info_classif",
        fake_mutual_info_classif,
    )

    result = selector.select(X, y, k=2)

    assert result == ["strong_signal", "noise_feature"]


# ---------------------------------------------------------------------
# Invalid input rejection (delegated to BaseSelector)
# ---------------------------------------------------------------------

def test_invalid_X_type_rejected(selector, informative_X_y):
    _, y = informative_X_y
    with pytest.raises(TypeError):
        selector.select(X=[[0.1, 0.2], [0.3, 0.4]], y=y, k=1)


def test_invalid_y_type_rejected(selector, informative_X_y):
    X, _ = informative_X_y
    with pytest.raises(TypeError):
        selector.select(X=X, y=list(range(len(X))), k=1)


def test_invalid_k_rejected(selector, informative_X_y):
    X, y = informative_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=0)


def test_k_exceeding_columns_rejected(selector, informative_X_y):
    X, y = informative_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=X.shape[1] + 1)


# ---------------------------------------------------------------------
# Non-mutation of input
# ---------------------------------------------------------------------

def test_input_dataframe_is_not_modified(selector, informative_X_y):
    X, y = informative_X_y
    X_before = X.copy(deep=True)

    selector.select(X, y, k=1)

    pd.testing.assert_frame_equal(X, X_before)