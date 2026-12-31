"""
test_rfe.py

Tests for RFESelector. Uses small, hand-constructed synthetic data
only - no real CICIDS2017 data.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

from src.feature_selection.methods.rfe import RFESelector


@pytest.fixture
def selector():
    return RFESelector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic, MinMax-scale-like ([0, 1] range), binary-label dataset
    with enough rows for RFE's repeated LogisticRegression fits to
    behave stably.

    Columns, in original DataFrame order:
        "strong_signal" (col 0) - near-perfectly predictive
        "weak_signal"   (col 1) - mildly predictive
        "noise_a"       (col 2) - uninformative, non-constant
        "noise_b"       (col 3) - uninformative, non-constant

    Ranking/selection correctness is NOT assumed from how values
    "look" - it is verified independently via a direct RFE(...).fit(...)
    call using the exact same fixed configuration as the selector, in
    the dedicated comparison test below.
    """
    rng = np.random.RandomState(42)
    n = 40
    y = pd.Series([0] * (n // 2) + [1] * (n // 2))

    strong_signal = np.concatenate([
        rng.normal(loc=0.0, scale=0.05, size=n // 2),
        rng.normal(loc=1.0, scale=0.05, size=n // 2),
    ])
    weak_signal = np.concatenate([
        rng.normal(loc=0.4, scale=0.15, size=n // 2),
        rng.normal(loc=0.6, scale=0.15, size=n // 2),
    ])
    noise_a = rng.uniform(0.0, 1.0, size=n)
    noise_b = rng.uniform(0.0, 1.0, size=n)

    X = pd.DataFrame({
        "strong_signal": strong_signal,
        "weak_signal": weak_signal,
        "noise_a": noise_a,
        "noise_b": noise_b,
    })
    return X, y


def build_reference_rfe(k: int) -> RFE:
    """Independently constructs the exact same RFE pipeline as the selector."""
    estimator = LogisticRegression(
        solver="liblinear", l1_ratio=0, C=1.0, max_iter=1000, random_state=42
    )
    return RFE(estimator=estimator, n_features_to_select=k, step=1)


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_rfe_selector(selector):
    assert selector is not None


def test_method_name_is_rfe(selector):
    assert selector.method_name == "RFE"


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
    assert result == ["strong_signal"]


def test_select_with_k_equal_total_columns(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert len(result) == X.shape[1]
    # k == all columns -> every column selected, in original order.
    assert result == list(X.columns)


# ---------------------------------------------------------------------
# Independent sklearn RFE verification
# ---------------------------------------------------------------------

def test_rfe_matches_independent_sklearn_computation(selector, informative_X_y):
    X, y = informative_X_y
    k = 2

    reference = build_reference_rfe(k)
    reference.fit(X, y)
    expected = [
        name for name, is_selected in zip(X.columns, reference.support_)
        if is_selected
    ]

    result = selector.select(X, y, k=k)

    assert result == expected


# ---------------------------------------------------------------------
# Original column order preservation
# ---------------------------------------------------------------------

def test_selected_features_preserve_original_column_order(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=3)

    # Whatever subset of 3 is chosen, their relative order in `result`
    # must match their relative order in X.columns.
    original_order_indices = [list(X.columns).index(name) for name in result]
    assert original_order_indices == sorted(original_order_indices)


# ---------------------------------------------------------------------
# Most informative feature is selected
# ---------------------------------------------------------------------

def test_most_informative_feature_is_selected(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert "strong_signal" in result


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
# Determinism
# ---------------------------------------------------------------------

def test_results_are_deterministic_across_repeated_calls(selector, informative_X_y):
    X, y = informative_X_y
    result_1 = selector.select(X, y, k=2)
    result_2 = selector.select(X, y, k=2)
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
# Constant feature is not preferred over an informative feature
# ---------------------------------------------------------------------

def test_constant_feature_is_not_preferred_over_informative_feature(selector, informative_X_y):
    X, y = informative_X_y
    X = X.copy()
    X["constant_feature"] = 7.0  # zero variance, no separating information

    result = selector.select(X, y, k=1)

    assert result == ["strong_signal"]
    assert "constant_feature" not in result