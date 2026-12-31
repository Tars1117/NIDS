"""
test_anova.py

Tests for ANOVASelector. Uses small, hand-constructed synthetic data
only - no real CICIDS2017 data.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import f_classif

from src.feature_selection.methods.anova import ANOVASelector


@pytest.fixture
def selector():
    return ANOVASelector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic dataset where ranking is predictable by construction.

    IMPORTANT DESIGN NOTE (corrected from an earlier version):
    'strong_signal' is constructed with a LARGE but FINITE F-statistic -
    i.e. clear separation between classes, but with nonzero within-class
    variance. An earlier version of this fixture used values with ZERO
    within-class variance (e.g. [0,0,0,0,10,10,10,10]), which produces
    an ANOVA F-statistic of +infinity (division by a zero denominator).
    ANOVASelector's documented edge-case rule treats ANY non-finite
    F-statistic (NaN or +/-inf) as the lowest possible rank - a rule
    intended to catch NaN from truly constant/uninformative features,
    not to catch +inf from a perfectly-separating one. That earlier
    fixture therefore tested the non-finite-handling code path (already
    covered separately by the constant-feature tests below) rather than
    genuinely testing ranking among normal, finite F-statistics, which
    is this fixture's actual purpose.

    - 'strong_signal': clear class separation, nonzero within-class
      variance -> large but FINITE F-statistic (highest)
    - 'weak_signal': only mild separation -> moderate F-statistic
    - 'no_signal': nearly identical distribution regardless of class
      -> low F-statistic (lowest, but still finite)
    """
    X = pd.DataFrame({
        "strong_signal": [0, 1, -1, 0, 9, 10, 11, 10],
        "weak_signal":   [1, 2, 1, 2, 3, 4, 3, 4],
        "no_signal":     [5, 5, 5, 5, 5, 5, 5, 5.001],
    })
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    return X, y


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_anova_selector(selector):
    assert selector.method_name == "ANOVA"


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
    assert result[0] == "strong_signal"  # highest finite F-statistic by construction


def test_select_with_k_equal_total_columns(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert len(result) == X.shape[1]
    assert set(result) == set(X.columns)


# ---------------------------------------------------------------------
# Ranking correctness - verified against an independent f_classif call
# ---------------------------------------------------------------------

def test_ranking_matches_independent_f_classif_computation(selector, informative_X_y):
    X, y = informative_X_y

    f_stats, _ = f_classif(X, y)
    expected_order = [
        X.columns[i]
        for i in sorted(range(len(X.columns)), key=lambda i: -f_stats[i])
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
        selector.select(X=[[1, 2], [3, 4]], y=y, k=1)


def test_invalid_k_rejected(selector, informative_X_y):
    X, y = informative_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=0)


def test_k_exceeding_columns_rejected(selector, informative_X_y):
    X, y = informative_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=X.shape[1] + 1)


# ---------------------------------------------------------------------
# Edge case: constant (zero-variance) feature
# ---------------------------------------------------------------------

def test_constant_feature_does_not_outrank_informative_features(selector):
    X = pd.DataFrame({
        "strong_signal": [0, 1, -1, 0, 9, 10, 11, 10],
        "constant_feature": [7, 7, 7, 7, 7, 7, 7, 7],  # zero variance -> NaN F-stat
    })
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    result = selector.select(X, y, k=1)

    assert result[0] == "strong_signal"
    assert "constant_feature" not in result


def test_constant_feature_ranked_last_when_k_equals_all_columns(selector):
    X = pd.DataFrame({
        "strong_signal": [0, 1, -1, 0, 9, 10, 11, 10],
        "constant_feature": [7, 7, 7, 7, 7, 7, 7, 7],
    })
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    result = selector.select(X, y, k=2)

    assert result[-1] == "constant_feature"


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