"""
test_base_selector.py

Tests for BaseSelector's shared contract and input validation ONLY.
Uses a minimal concrete dummy subclass since BaseSelector is abstract,
and a tiny synthetic dataset. Does NOT test any specific feature-selection
ranking logic (ANOVA, Chi-squared, etc.) - those don't exist yet.
Does NOT use real CICIDS2017 data.
"""

import pandas as pd
import pytest

from src.feature_selection.base_selector import BaseSelector


class ConcreteTestSelector(BaseSelector):
    """
    Minimal concrete subclass used only for testing BaseSelector's shared
    validation logic. Not a real feature-selection method - select()
    here just returns the first k column names, with no actual ranking.
    """

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        self._validate_inputs(X, y, k)
        return list(X.columns[:k])


@pytest.fixture
def selector():
    return ConcreteTestSelector(method_name="dummy")


@pytest.fixture
def sample_X_y():
    X = pd.DataFrame({
        "feat_a": [1, 2, 3, 4],
        "feat_b": [10, 20, 30, 40],
        "feat_c": [100, 200, 300, 400],
    })
    y = pd.Series([0, 1, 0, 1])
    return X, y


# ---------------------------------------------------------------------
# Contract: abstract instantiation is blocked
# ---------------------------------------------------------------------

def test_cannot_instantiate_base_selector_directly():
    with pytest.raises(TypeError):
        BaseSelector(method_name="dummy")


# ---------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------

def test_select_returns_requested_number_of_features(selector, sample_X_y):
    X, y = sample_X_y
    result = selector.select(X, y, k=2)
    assert len(result) == 2
    assert all(isinstance(name, str) for name in result)


def test_select_returns_valid_column_names(selector, sample_X_y):
    X, y = sample_X_y
    result = selector.select(X, y, k=2)
    assert set(result).issubset(set(X.columns))


# ---------------------------------------------------------------------
# Validation: type errors
# ---------------------------------------------------------------------

def test_validate_raises_typeerror_if_X_not_dataframe(selector, sample_X_y):
    _, y = sample_X_y
    with pytest.raises(TypeError):
        selector.select(X=[[1, 2], [3, 4]], y=y, k=1)


def test_validate_raises_typeerror_if_y_not_series(selector, sample_X_y):
    X, _ = sample_X_y
    with pytest.raises(TypeError):
        selector.select(X=X, y=[0, 1, 0, 1], k=1)


def test_validate_raises_typeerror_if_k_not_integer(selector, sample_X_y):
    X, y = sample_X_y
    with pytest.raises(TypeError):
        selector.select(X=X, y=y, k=2.5)


# ---------------------------------------------------------------------
# Validation: value errors
# ---------------------------------------------------------------------

def test_validate_raises_valueerror_if_row_counts_mismatch(selector, sample_X_y):
    X, _ = sample_X_y
    mismatched_y = pd.Series([0, 1])  # only 2 rows, X has 4
    with pytest.raises(ValueError):
        selector.select(X=X, y=mismatched_y, k=1)


def test_validate_raises_valueerror_if_k_is_zero(selector, sample_X_y):
    X, y = sample_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=0)


def test_validate_raises_valueerror_if_k_is_negative(selector, sample_X_y):
    X, y = sample_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=-1)


def test_validate_raises_valueerror_if_k_exceeds_available_columns(selector, sample_X_y):
    X, y = sample_X_y
    with pytest.raises(ValueError):
        selector.select(X=X, y=y, k=10)  # only 3 columns exist


def test_validate_raises_valueerror_if_X_has_no_columns(selector):
    empty_X = pd.DataFrame(index=[0, 1, 2])  # rows exist, no columns
    y = pd.Series([0, 1, 0])
    with pytest.raises(ValueError):
        selector.select(X=empty_X, y=y, k=1)


def test_validate_raises_valueerror_if_X_has_no_rows(selector):
    empty_X = pd.DataFrame(columns=["feat_a", "feat_b"])
    y = pd.Series([], dtype=int)
    with pytest.raises(ValueError):
        selector.select(X=empty_X, y=y, k=1)