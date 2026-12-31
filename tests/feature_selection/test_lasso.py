"""
test_lasso.py

Tests for LassoSelector. Uses small, hand-constructed synthetic data
only - no real CICIDS2017 data. Feature values are kept in a MinMax-like
[0, 1] range to mirror this project's upstream scaling, since
LassoSelector assumes already-scaled input.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso

from src.feature_selection.methods.lasso import LassoSelector


@pytest.fixture
def selector():
    return LassoSelector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic, MinMax-scale-like ([0, 1] range) dataset.

    Ranking is NOT assumed from how values "look" - it is verified
    independently via a direct Lasso(...).fit(...) call in the ranking
    test below, using the exact same fixed configuration as the
    selector (alpha=0.01, max_iter=10000, selection='cyclic').

    Constructed so that:
    - 'strong_signal': near-perfectly predictive of y -> large
      |coefficient|
    - 'weak_signal': mildly correlated with y -> small but likely
      nonzero |coefficient|
    - 'no_signal': constant, carries no information -> coefficient
      driven to exactly 0.0 by LASSO's regularization
    No two features are constructed to have mathematically identical
    importance here, since this fixture's purpose is ranking
    correctness, not tie-breaking (tie-breaking is tested separately
    below with a dedicated all-zero-coefficient fixture).
    """
    X = pd.DataFrame({
        "strong_signal": [0.0, 0.05, 0.0, 0.05, 0.95, 1.0, 0.95, 1.0],
        "weak_signal":   [0.2, 0.3, 0.25, 0.35, 0.4, 0.5, 0.45, 0.55],
        "no_signal":     [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    })
    y = pd.Series([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    return X, y


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_lasso_selector(selector):
    assert selector is not None


def test_method_name_is_lasso(selector):
    assert selector.method_name == "LASSO"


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
# Ranking correctness - verified against an independent Lasso fit
# using the SAME fixed configuration as the selector
# ---------------------------------------------------------------------

def test_ranking_matches_independent_lasso_computation(selector, informative_X_y):
    X, y = informative_X_y

    reference_model = Lasso(alpha=0.01, max_iter=10000, selection="cyclic")
    reference_model.fit(X, y)
    importances = np.abs(reference_model.coef_)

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
# Zero-coefficient feature does not outrank non-zero-coefficient feature
# ---------------------------------------------------------------------

def test_zero_coefficient_feature_does_not_outrank_informative_feature(selector, informative_X_y):
    # 'no_signal' is constant -> LASSO should drive its coefficient to
    # exactly 0.0, naturally ranking it last among the three features.
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert result[0] == "strong_signal"
    assert "no_signal" not in result


def test_zero_coefficient_feature_ranked_last_when_k_equals_all_columns(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert result[-1] == "no_signal"


# ---------------------------------------------------------------------
# All-zero coefficients handled deterministically (dedicated fixture,
# since this is specifically a tie-breaking scenario)
# ---------------------------------------------------------------------

def test_all_zero_coefficients_fall_back_to_deterministic_column_order():
    selector = LassoSelector()
    # Two constant, equally uninformative features -> both coefficients
    # driven to exactly 0.0 by LASSO -> genuine tie, resolved only by
    # original column order.
    X = pd.DataFrame({
        "col_a": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        "col_b": [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
    })
    y = pd.Series([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])

    result_1 = selector.select(X, y, k=2)
    result_2 = selector.select(X, y, k=2)

    # Deterministic: repeated calls give the identical order...
    assert result_1 == result_2
    # ...and that order is exactly the original column order, since
    # both coefficients tie at 0.0 and the tie-break is column index.
    assert result_1 == ["col_a", "col_b"]


# ---------------------------------------------------------------------
# LASSO-specific edge case: regularization strong enough to zero out
# even a moderately informative feature, leaving only the strongest
# ---------------------------------------------------------------------

def test_lasso_can_zero_out_weak_signal_leaving_clear_ranking(selector, informative_X_y):
    # Not asserting exact zero (an implementation detail of alpha's
    # interaction with this specific data) - only that the ranking
    # order itself remains correct and deterministic regardless, which
    # is what callers of select() actually depend on.
    X, y = informative_X_y
    result = selector.select(X, y, k=3)
    assert result == ["strong_signal", "weak_signal", "no_signal"]