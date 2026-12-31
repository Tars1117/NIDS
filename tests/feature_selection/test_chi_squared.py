"""
test_chi_squared.py

Tests for ChiSquaredSelector. Uses small, hand-constructed synthetic
data with NON-NEGATIVE values only - no real CICIDS2017 data.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import chi2

from src.feature_selection.methods.chi_squared import ChiSquaredSelector


@pytest.fixture
def selector():
    return ChiSquaredSelector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic, NON-NEGATIVE dataset where ranking is predictable.

    Ranking is NOT assumed from how "far apart" raw values look - it is
    verified independently via a direct chi2(X, y) call in the ranking
    test below. These values were chosen so that:
    - 'strong_signal': large difference in per-class sums -> high chi2
    - 'weak_signal': small difference in per-class sums -> low-moderate chi2
    - 'no_signal': identical per-class sums -> chi2 == 0 (lowest, but finite)
    """
    X = pd.DataFrame({
        "strong_signal": [1, 1, 1, 1, 10, 10, 10, 10],
        "weak_signal":   [1, 2, 1, 2, 3, 4, 3, 4],
        "no_signal":     [5, 5, 5, 5, 5, 5, 5, 5],
    })
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    return X, y


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_chi_squared_selector(selector):
    assert selector is not None


def test_method_name_is_chi_squared(selector):
    assert selector.method_name == "Chi-Squared"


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
# Ranking correctness - verified against an independent chi2 call
# (NOT assumed from how "far apart" raw values look)
# ---------------------------------------------------------------------

def test_ranking_matches_independent_chi2_computation(selector, informative_X_y):
    X, y = informative_X_y

    chi2_stats, _ = chi2(X, y)
    expected_order = [
        X.columns[i]
        for i in sorted(range(len(X.columns)), key=lambda i: -chi2_stats[i])
    ]

    result = selector.select(X, y, k=X.shape[1])

    assert result == expected_order


def test_most_class_associated_feature_ranked_first(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=3)
    assert result[0] == "strong_signal"


# ---------------------------------------------------------------------
# Negative value rejection
# ---------------------------------------------------------------------

def test_negative_values_raise_value_error(selector):
    X = pd.DataFrame({
        "feat_a": [1, 2, -3, 4],
        "feat_b": [5, 6, 7, 8],
    })
    y = pd.Series([0, 0, 1, 1])

    with pytest.raises(ValueError, match="non-negative"):
        selector.select(X, y, k=1)


def test_single_negative_value_in_otherwise_valid_data_is_rejected(selector, informative_X_y):
    X, y = informative_X_y
    X_with_negative = X.copy()
    X_with_negative.loc[0, "weak_signal"] = -1

    with pytest.raises(ValueError, match="non-negative"):
        selector.select(X_with_negative, y, k=1)


# ---------------------------------------------------------------------
# Invalid input rejection (delegated to BaseSelector)
# ---------------------------------------------------------------------

def test_invalid_X_type_rejected(selector, informative_X_y):
    _, y = informative_X_y
    with pytest.raises(TypeError):
        selector.select(X=[[1, 2], [3, 4]], y=y, k=1)


def test_invalid_y_type_rejected(selector, informative_X_y):
    X, _ = informative_X_y
    with pytest.raises(TypeError):
        selector.select(X=X, y=[0, 1, 0, 1, 0, 1, 0, 1], k=1)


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
# Constant non-informative feature does not incorrectly outrank
# ---------------------------------------------------------------------

def test_constant_nonnegative_feature_does_not_outrank_informative_feature(selector, informative_X_y):
    # 'no_signal' in the fixture is a nonzero constant (chi2 == 0,
    # the natural minimum - not a non-finite edge case).
    X, y = informative_X_y
    result = selector.select(X, y, k=1)
    assert result[0] == "strong_signal"
    assert "no_signal" not in result


def test_constant_feature_ranked_last_when_k_equals_all_columns(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert result[-1] == "no_signal"


# ---------------------------------------------------------------------
# Additional: non-finite statistic handling (all-zero feature)
# Not in the original 17-item list, but required by the stated
# implementation requirement to "handle non-finite chi-squared
# statistics deterministically" - included for completeness.
# ---------------------------------------------------------------------

def test_all_zero_feature_produces_nonfinite_statistic_and_is_ranked_last(selector):
    X = pd.DataFrame({
        "strong_signal": [1, 1, 1, 1, 10, 10, 10, 10],
        "all_zero_feature": [0, 0, 0, 0, 0, 0, 0, 0],
    })
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    result = selector.select(X, y, k=1)

    assert result[0] == "strong_signal"
    assert "all_zero_feature" not in result