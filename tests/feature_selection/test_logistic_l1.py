"""
test_logistic_l1.py

Tests for LogisticL1Selector. Uses small, hand-constructed synthetic
data only - no real CICIDS2017 data. Feature values are kept in a
MinMax-like [0, 1] range to mirror this project's upstream scaling,
since LogisticL1Selector assumes already-scaled input.

This selector is BINARY CLASSIFICATION ONLY (see production module
docstring for rationale) - multiclass targets are explicitly rejected.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.feature_selection.methods.logistic_l1 import LogisticL1Selector


@pytest.fixture
def selector():
    return LogisticL1Selector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic, MinMax-scale-like ([0, 1] range), BINARY-label dataset
    (this project's actual and only use case).

    Ranking is NOT assumed from how values "look" - it is verified
    independently via a direct LogisticRegression(...).fit(...) call
    using the exact same fixed configuration as the selector, in the
    ranking test below.
    """
    X = pd.DataFrame({
        "strong_signal": [0.0, 0.05, 0.0, 0.05, 0.95, 1.0, 0.95, 1.0],
        "weak_signal":   [0.2, 0.3, 0.25, 0.35, 0.4, 0.5, 0.45, 0.55],
        "no_signal":     [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    })
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    return X, y


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_logistic_l1_selector(selector):
    assert selector is not None


def test_method_name_is_logistic_regression_l1(selector):
    assert selector.method_name == "Logistic Regression L1"


def test_select_returns_a_list(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=2)
    assert isinstance(result, list)


def test_select_returns_exactly_k_features(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=2)
    assert len(result) == 2


def test_select_returns_valid_column_names(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=2)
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
# Ranking correctness - verified against an independent LogisticRegression
# fit using the SAME fixed configuration as the selector
# ---------------------------------------------------------------------

def test_ranking_matches_independent_logistic_l1_computation(selector, informative_X_y):
    X, y = informative_X_y

    reference_model = LogisticRegression(
        solver="liblinear", l1_ratio=1, C=1.0, max_iter=1000, random_state=42
    )
    reference_model.fit(X, y)
    importances = np.abs(reference_model.coef_[0])

    expected_order = [
        X.columns[i]
        for i in sorted(range(len(X.columns)), key=lambda i: -importances[i])
    ]

    result = selector.select(X, y, k=X.shape[1])

    assert result == expected_order


def test_most_informative_feature_ranked_first(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=3)
    assert result[0] == "strong_signal"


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
        selector.select(X=X, y=[0, 0, 0, 0, 1, 1, 1, 1], k=1)


def test_invalid_k_rejected(selector, informative_X_y):
    X, y = informative_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=0)


def test_k_exceeding_columns_rejected(selector, informative_X_y):
    X, y = informative_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=X.shape[1] + 1)


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------

def test_results_are_deterministic_across_repeated_calls(selector, informative_X_y):
    X, y = informative_X_y
    result_1 = selector.select(X, y, k=3)
    result_2 = selector.select(X, y, k=3)
    assert result_1 == result_2


# ---------------------------------------------------------------------
# Non-mutation of input
# ---------------------------------------------------------------------

def test_input_dataframe_is_not_modified(selector, informative_X_y):
    X, y = informative_X_y
    X_before = X.copy(deep=True)

    selector.select(X, y, k=2)

    pd.testing.assert_frame_equal(X, X_before)


# ---------------------------------------------------------------------
# Zero-coefficient feature does not outrank informative feature
# ---------------------------------------------------------------------

def test_zero_coefficient_feature_does_not_outrank_informative_feature(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert result[0] == "strong_signal"
    assert "no_signal" not in result


def test_zero_coefficient_feature_ranked_last_when_k_equals_all_columns(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert result[-1] == "no_signal"


# ---------------------------------------------------------------------
# All-zero coefficients handled deterministically (dedicated fixture)
# ---------------------------------------------------------------------

def test_all_zero_coefficients_fall_back_to_deterministic_column_order():
    selector = LogisticL1Selector()
    X = pd.DataFrame({
        "col_a": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        "col_b": [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
    })
    y = pd.Series([0, 1, 0, 1, 0, 1])

    result_1 = selector.select(X, y, k=2)
    result_2 = selector.select(X, y, k=2)

    assert result_1 == result_2
    assert result_1 == ["col_a", "col_b"]


# ---------------------------------------------------------------------
# Binary-classification coefficient shape sanity check
# ---------------------------------------------------------------------

def test_binary_classification_produces_single_coefficient_row(informative_X_y):
    X, y = informative_X_y
    model = LogisticRegression(
        solver="liblinear", l1_ratio=1, C=1.0, max_iter=1000, random_state=42
    )
    model.fit(X, y)
    assert model.coef_.shape == (1, X.shape[1])


# ---------------------------------------------------------------------
# Multiclass input is explicitly rejected (replaces the two removed
# multiclass-support tests, per the Option A decision)
# ---------------------------------------------------------------------

def test_multiclass_input_is_explicitly_rejected(selector):
    X = pd.DataFrame({
        "feat_a": [0.0, 0.1, 0.5, 0.5, 0.9, 1.0, 0.2, 0.8],
        "feat_b": [0.9, 0.8, 0.5, 0.4, 0.1, 0.0, 0.7, 0.3],
    })
    y = pd.Series([0, 0, 1, 1, 2, 2, 0, 2])  # three classes

    with pytest.raises(ValueError, match="binary classification only"):
        selector.select(X, y, k=2)