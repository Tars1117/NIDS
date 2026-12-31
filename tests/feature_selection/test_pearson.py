"""
test_pearson.py

Tests for PearsonCorrelationSelector. Uses small, hand-constructed
synthetic data only - no real CICIDS2017 data.
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_selection.methods.pearson import PearsonCorrelationSelector


@pytest.fixture
def selector():
    return PearsonCorrelationSelector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic dataset with deliberately distinct, independently-
    verifiable Pearson correlations:
        "feature_pos_strong": strong POSITIVE correlation with y
        "feature_neg_strong": strong NEGATIVE correlation with y
          (included specifically to test that absolute value, not
          signed correlation, governs ranking)
        "feature_weak":        weaker, positive correlation with y
        "noise_feature":       essentially uncorrelated with y
        "constant_feature":    zero variance -> NaN correlation

    Ranking is NOT assumed from how values "look" - it is verified
    independently via a direct column.corr(y) computation in the
    ranking test below.
    """
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    X = pd.DataFrame({
        "feature_pos_strong": [0.0, 0.05, 0.0, 0.05, 0.95, 1.0, 0.95, 1.0],
        "feature_neg_strong": [1.0, 0.95, 1.0, 0.95, 0.05, 0.0, 0.05, 0.0],
        "feature_weak":       [0.3, 0.4, 0.2, 0.5, 0.4, 0.6, 0.3, 0.7],
        "noise_feature":      [0.5, 0.1, 0.9, 0.3, 0.6, 0.2, 0.8, 0.4],
        "constant_feature":   [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    })
    return X, y


def independent_expected_order(X: pd.DataFrame, y: pd.Series) -> list[str]:
    """
    Independently computes the expected selection order WITHOUT calling
    any selector code - used by the ranking-verification test.

    Applies the same explicit zero-variance precondition check as the
    production selector (skip .corr() when either operand has zero
    variance) so this independent computation does not itself emit
    RuntimeWarnings for the mathematically undefined cases - the
    resulting NaN/non-finite values and final ranking are identical
    either way; only the warning is avoided.
    """
    y_std = y.std()
    target_is_constant = (not np.isfinite(y_std)) or y_std == 0

    abs_correlations = {}
    for col in X.columns:
        if target_is_constant:
            abs_correlations[col] = np.nan
            continue
        col_std = X[col].std()
        if (not np.isfinite(col_std)) or col_std == 0:
            abs_correlations[col] = np.nan
        else:
            abs_correlations[col] = abs(X[col].corr(y))

    rank_keys = [
        abs_correlations[col] if np.isfinite(abs_correlations[col]) else -np.inf
        for col in X.columns
    ]
    ranked = sorted(range(len(X.columns)), key=lambda i: (-rank_keys[i], i))
    return [X.columns[i] for i in ranked]
# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_pearson_selector(selector):
    assert selector is not None


def test_method_name_is_pearson_correlation(selector):
    assert selector.method_name == "Pearson Correlation"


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
    # feature_pos_strong and feature_neg_strong are both near |r|=1;
    # feature_pos_strong appears first in X.columns, so it wins any
    # near-tie via the deterministic column-order tie-break.
    assert result[0] in ("feature_pos_strong", "feature_neg_strong")


def test_select_with_k_equal_total_columns(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert len(result) == X.shape[1]
    assert set(result) == set(X.columns)


# ---------------------------------------------------------------------
# Ranking correctness - verified against an independent computation
# (not calling any private selector helper)
# ---------------------------------------------------------------------

def test_ranking_matches_independent_pearson_computation(selector, informative_X_y):
    X, y = informative_X_y
    expected_order = independent_expected_order(X, y)

    result = selector.select(X, y, k=X.shape[1])

    assert result == expected_order


def test_most_strongly_correlated_feature_ranked_first(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=3)
    assert result[0] in ("feature_pos_strong", "feature_neg_strong")
    assert result[0] != "noise_feature"
    assert result[0] != "constant_feature"


# ---------------------------------------------------------------------
# Negative correlation uses absolute value
# ---------------------------------------------------------------------

def test_negative_correlation_uses_absolute_value(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=2)
    # Both strongly-correlated features (one positive, one negative)
    # must be selected ahead of the weak/noise/constant features -
    # proving ranking is based on |correlation|, not signed correlation
    # (a signed-only ranking would rank feature_neg_strong near the
    # bottom, since its raw correlation is close to -1).
    assert set(result) == {"feature_pos_strong", "feature_neg_strong"}


# ---------------------------------------------------------------------
# Constant feature ranked last
# ---------------------------------------------------------------------

def test_constant_feature_is_ranked_last(selector, informative_X_y):
    X, y = informative_X_y
    result = selector.select(X, y, k=X.shape[1])
    assert result[-1] == "constant_feature"


# ---------------------------------------------------------------------
# Exact tie: engineered perfect +1 / -1 correlation
# ---------------------------------------------------------------------

def test_equal_correlation_uses_original_column_order():
    selector = PearsonCorrelationSelector()
    y = pd.Series([0, 1, 0, 1, 0, 1])
    X = pd.DataFrame({
        "feature_positive": y,          # corr = +1.0 exactly
        "feature_negative": 1 - y,      # corr = -1.0 exactly -> |corr| = 1.0
    })

    result = selector.select(X, y, k=2)

    # Both have |correlation| == 1.0 exactly -> genuine tie -> resolved
    # by original column order: feature_positive (index 0) first.
    assert result == ["feature_positive", "feature_negative"]


# ---------------------------------------------------------------------
# All-nonfinite correlations (every feature constant)
# ---------------------------------------------------------------------

def test_all_nonfinite_correlations_use_column_order():
    selector = PearsonCorrelationSelector()
    X = pd.DataFrame({
        "col_a": [5.0] * 8,
        "col_b": [3.0] * 8,
        "col_c": [9.0] * 8,
    })
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    result = selector.select(X, y, k=2)

    # All correlations are NaN (every feature is constant) -> all tie
    # at the lowest rank -> original column order governs.
    assert result == ["col_a", "col_b"]


def test_constant_target_handled_deterministically():
    """
    Defensive test: this project's real target is always binary with
    both classes present, but a constant y is tested here to confirm
    deterministic, non-crashing behavior per the documented rule
    (every correlation becomes NaN -> original column order governs).
    """
    selector = PearsonCorrelationSelector()
    X = pd.DataFrame({
        "feature_a": [0.1, 0.5, 0.9, 0.2, 0.8, 0.4],
        "feature_b": [0.3, 0.6, 0.1, 0.9, 0.2, 0.7],
    })
    y = pd.Series([1, 1, 1, 1, 1, 1])  # constant target

    result = selector.select(X, y, k=2)

    assert result == ["feature_a", "feature_b"]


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
    result_1 = selector.select(X, y, k=3)
    result_2 = selector.select(X, y, k=3)
    assert result_1 == result_2


# ---------------------------------------------------------------------
# Non-mutation of input
# ---------------------------------------------------------------------

def test_input_dataframe_is_not_modified(selector, informative_X_y):
    X, y = informative_X_y
    X_before = X.copy(deep=True)
    y_before = y.copy(deep=True)

    selector.select(X, y, k=2)

    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)