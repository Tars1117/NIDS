"""
test_random_forest.py

Tests for RandomForestSelector. Uses small, hand-constructed synthetic
data only - no real CICIDS2017 data.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.feature_selection.methods.random_forest import RandomForestSelector


@pytest.fixture
def selector():
    return RandomForestSelector()


@pytest.fixture
def informative_X_y():
    """
    Synthetic dataset with 40 rows (enough for Random Forest's
    bootstrap sampling to behave stably and reproducibly), constructed
    so that:
    - 'strong_signal': near-perfectly predicts the class -> should be
      given high importance by Random Forest.
    - 'weak_signal': mildly associated with the class.
    - 'noise_feature': random values with real variance, but generated
      independently of y (via a fixed-seed RandomState for
      reproducibility) -> should receive low importance, but is NOT
      constant (distinguishing it from the dedicated constant-feature
      tests below).

    Ranking is NOT assumed from how values "look" - it is verified
    independently via a direct RandomForestClassifier(...).fit(...)
    call using the exact same fixed configuration as the selector, in
    the ranking test below.
    """
    rng = np.random.RandomState(42)
    n = 40
    y = pd.Series([0] * (n // 2) + [1] * (n // 2))

    strong_signal = np.concatenate([
        rng.normal(loc=0.0, scale=0.05, size=n // 2),
        rng.normal(loc=1.0, scale=0.05, size=n // 2),
    ])
    weak_signal = np.concatenate([
        rng.normal(loc=0.4, scale=0.2, size=n // 2),
        rng.normal(loc=0.6, scale=0.2, size=n // 2),
    ])
    noise_feature = rng.uniform(0.0, 1.0, size=n)

    X = pd.DataFrame({
        "strong_signal": strong_signal,
        "weak_signal": weak_signal,
        "noise_feature": noise_feature,
    })
    return X, y


RF_CONFIG = dict(n_estimators=100, random_state=42, n_jobs=-1)


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_random_forest_selector(selector):
    assert selector is not None


def test_method_name_is_random_forest(selector):
    assert selector.method_name == "Random Forest"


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
# Ranking correctness - verified against an independent RandomForest fit
# using the SAME fixed configuration as the selector
# ---------------------------------------------------------------------

def test_ranking_matches_independent_random_forest_computation(selector, informative_X_y):
    X, y = informative_X_y

    reference_model = RandomForestClassifier(**RF_CONFIG)
    reference_model.fit(X, y)
    importances = reference_model.feature_importances_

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

    selector.select(X, y, k=2)

    pd.testing.assert_frame_equal(X, X_before)


# ---------------------------------------------------------------------
# Constant feature does not outrank informative feature
# ---------------------------------------------------------------------

def test_constant_feature_does_not_outrank_informative_feature(selector, informative_X_y):
    X, y = informative_X_y
    X = X.copy()
    X["constant_feature"] = 7.0  # zero variance -> no valid split -> importance 0.0

    result = selector.select(X, y, k=1)

    assert result[0] == "strong_signal"
    assert "constant_feature" not in result


# ---------------------------------------------------------------------
# Equal (tied) importance - two constant features among informative ones
# -> both provably receive exactly 0.0 importance (a genuine, exact tie)
# ---------------------------------------------------------------------

def test_equal_importance_uses_original_column_order(selector, informative_X_y):
    X, y = informative_X_y
    X = X.copy()
    # Two constant features, in a specific column order: 'tied_b' is
    # added BEFORE 'tied_a' in dict insertion, but since we need to
    # control the ORIGINAL column order precisely, we build X directly.
    X_with_ties = pd.DataFrame({
        "strong_signal": X["strong_signal"],
        "tied_first": [3.0] * len(X),   # constant -> importance 0.0
        "tied_second": [9.0] * len(X),  # constant -> importance 0.0
    })

    result = selector.select(X_with_ties, y, k=3)

    # 'strong_signal' is informative -> ranked first.
    assert result[0] == "strong_signal"
    # Both tied features have importance 0.0 (a genuine, provable tie,
    # since neither constant feature can ever be used in a split) ->
    # the tie-break must preserve original column order: 'tied_first'
    # (column index 1) before 'tied_second' (column index 2).
    assert result[1] == "tied_first"
    assert result[2] == "tied_second"


# ---------------------------------------------------------------------
# All-zero importances - every feature constant -> full-k deterministic
# column-order fallback
# ---------------------------------------------------------------------

def test_all_zero_importances_use_deterministic_column_order(selector):
    X = pd.DataFrame({
        "col_a": [5.0] * 10,
        "col_b": [3.0] * 10,
        "col_c": [9.0] * 10,
    })
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

    result_1 = selector.select(X, y, k=3)
    result_2 = selector.select(X, y, k=3)

    assert result_1 == result_2
    assert result_1 == ["col_a", "col_b", "col_c"]