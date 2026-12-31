"""
test_enfs.py

Tests for EnsembleFeatureSelector (EnFS). Uses small, hand-constructed
synthetic data and lightweight FakeSelector instances for unit-testing
voting logic in isolation, plus one integration test wiring in the 8
real selectors. No real CICIDS2017 data is used.
"""

import pandas as pd
import pytest

from src.feature_selection.enfs import EnsembleFeatureSelector
from src.feature_selection.methods.anova import ANOVASelector
from src.feature_selection.methods.chi_squared import ChiSquaredSelector
from src.feature_selection.methods.lasso import LassoSelector
from src.feature_selection.methods.logistic_l1 import LogisticL1Selector
from src.feature_selection.methods.mutual_information import MutualInformationSelector
from src.feature_selection.methods.pearson import PearsonCorrelationSelector
from src.feature_selection.methods.random_forest import RandomForestSelector
from src.feature_selection.methods.rfe import RFESelector


class FakeSelector:
    """
    Lightweight deterministic fake selector for isolating EnFS voting
    logic from any real ML computation. Records every call it receives
    so tests can verify integration behavior (all selectors called,
    with the same X/y/k).
    """

    def __init__(self, selected_features, method_name="Fake"):
        self.selected_features = selected_features
        self.method_name = method_name
        self.call_log = []

    def select(self, X, y, k):
        self.call_log.append({"X": X, "y": y, "k": k})
        return self.selected_features[:k]


@pytest.fixture
def sample_X_y():
    X = pd.DataFrame({
        "feat_a": [0, 1, 0, 1, 0, 1],
        "feat_b": [1, 0, 1, 0, 1, 0],
        "feat_c": [0, 0, 1, 1, 0, 1],
        "feat_d": [1, 1, 0, 0, 1, 0],
    })
    y = pd.Series([0, 1, 0, 1, 0, 1])
    return X, y


def make_fake_selectors(selections: list[list[str]]) -> list[FakeSelector]:
    """Builds exactly 8 FakeSelectors, each pre-programmed to 'select' a given list."""
    assert len(selections) == 8
    return [
        FakeSelector(sel, method_name=f"Fake{i}")
        for i, sel in enumerate(selections)
    ]


# ---------------------------------------------------------------------
# Basic construction / contract
# ---------------------------------------------------------------------

def test_can_instantiate_enfs_with_8_selectors():
    selectors = make_fake_selectors([["feat_a"]] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    assert enfs is not None


def test_requires_exactly_8_selectors():
    with pytest.raises(ValueError):
        EnsembleFeatureSelector(make_fake_selectors([["feat_a"]] * 8)[:7])


def test_method_name_is_enfs():
    selectors = make_fake_selectors([["feat_a"]] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    assert enfs.method_name == "EnFS"


def test_select_returns_a_list(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    result = enfs.select(X, y, k=2)
    assert isinstance(result, list)


def test_select_returns_exactly_k_features(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    result = enfs.select(X, y, k=2)
    assert len(result) == 2


def test_select_returns_valid_column_names(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    result = enfs.select(X, y, k=2)
    assert set(result).issubset(set(X.columns))


def test_select_with_k_equal_1(sample_X_y):
    X, y = sample_X_y
    # feat_a selected by all 8 -> must win k=1
    selectors = make_fake_selectors([["feat_a", "feat_b"]] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    result = enfs.select(X, y, k=1)
    assert result == ["feat_a"]


def test_select_with_k_equal_total_columns(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    result = enfs.select(X, y, k=X.shape[1])
    assert set(result) == set(X.columns)
    assert len(result) == X.shape[1]


def test_full_k_resolves_to_all_columns(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    result = enfs.select(X, y, k="full")
    assert set(result) == set(X.columns)
    assert len(result) == X.shape[1]


# ---------------------------------------------------------------------
# Voting behavior
# ---------------------------------------------------------------------

def test_feature_with_5_votes_meets_majority_threshold(sample_X_y):
    X, y = sample_X_y
    # feat_a selected by exactly 5 of 8 fakes.
    selections = [["feat_a"]] * 5 + [["feat_b"]] * 3
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    details = enfs.get_vote_details(X, y, k=1)
    assert details["vote_counts"]["feat_a"] == 5
    assert "feat_a" in details["majority_features"]


def test_feature_with_4_votes_does_not_meet_majority_threshold(sample_X_y):
    X, y = sample_X_y
    selections = [["feat_a"]] * 4 + [["feat_b"]] * 4
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    details = enfs.get_vote_details(X, y, k=1)
    assert details["vote_counts"]["feat_a"] == 4
    assert "feat_a" not in details["majority_features"]


def test_vote_counts_are_calculated_correctly(sample_X_y):
    X, y = sample_X_y
    selections = [
        ["feat_a", "feat_b"],
        ["feat_a"],
        ["feat_a", "feat_c"],
        ["feat_b"],
        ["feat_b", "feat_c"],
        ["feat_a"],
        ["feat_c"],
        ["feat_d"],
    ]
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    details = enfs.get_vote_details(X, y, k=2)
    assert details["vote_counts"] == {
        "feat_a": 4, "feat_b": 3, "feat_c": 3, "feat_d": 1,
    }


def test_final_ranking_prioritizes_higher_vote_counts(sample_X_y):
    X, y = sample_X_y
    selections = (
        [["feat_c"]] * 6     # feat_c: 6 votes
        + [["feat_a"]] * 1   # feat_a: 1 vote
        + [["feat_b"]] * 1   # feat_b: 1 vote
    )
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    result = enfs.select(X, y, k=1)
    assert result == ["feat_c"]


def test_equal_vote_counts_use_original_column_order(sample_X_y):
    X, y = sample_X_y
    # feat_b and feat_c both get exactly 5 votes; feat_b (col index 1)
    # precedes feat_c (col index 2) in X.columns.
    selections = [["feat_b", "feat_c"]] * 5 + [["feat_a"]] * 3
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    result = enfs.select(X, y, k=2)
    assert result == ["feat_b", "feat_c"]


def test_fallback_fills_remaining_positions_when_fewer_than_k_reach_majority(sample_X_y):
    X, y = sample_X_y
    # Only feat_a reaches majority (5 votes). k=3 requested, so the
    # remaining 2 slots must be filled by next-highest vote counts
    # (feat_b: 2 votes, feat_c: 1 vote) rather than failing.
    selections = (
        [["feat_a"]] * 5
        + [["feat_b"]] * 2
        + [["feat_c"]] * 1
    )
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    result = enfs.select(X, y, k=3)
    assert result == ["feat_a", "feat_b", "feat_c"]


def test_all_features_reach_majority_returns_expected_set(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    result = enfs.select(X, y, k=X.shape[1])
    assert set(result) == set(X.columns)


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------

def test_results_are_deterministic_across_repeated_calls(sample_X_y):
    X, y = sample_X_y
    selections = [["feat_a", "feat_b"]] * 4 + [["feat_c", "feat_d"]] * 4
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    result_1 = enfs.select(X, y, k=2)
    result_2 = enfs.select(X, y, k=2)
    assert result_1 == result_2


def test_ranking_does_not_depend_on_set_iteration_order(sample_X_y):
    X, y = sample_X_y
    # Deliberately unordered/overlapping selections to stress-test
    # that ranking relies on the explicit column_order list, not on
    # dict/set iteration order.
    selections = [
        ["feat_d", "feat_a"],
        ["feat_a", "feat_c"],
        ["feat_c", "feat_b"],
        ["feat_b", "feat_d"],
        ["feat_a", "feat_d"],
        ["feat_c", "feat_a"],
        ["feat_b", "feat_c"],
        ["feat_d", "feat_b"],
    ]
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    result_1 = enfs.select(X, y, k=4)
    result_2 = enfs.select(X, y, k=4)
    assert result_1 == result_2
    assert sorted(result_1) == sorted(X.columns)


# ---------------------------------------------------------------------
# Input safety
# ---------------------------------------------------------------------

def test_input_dataframe_is_not_modified(sample_X_y):
    X, y = sample_X_y
    X_before = X.copy(deep=True)
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)

    enfs.select(X, y, k=2)

    pd.testing.assert_frame_equal(X, X_before)


def test_invalid_X_type_rejected(sample_X_y):
    _, y = sample_X_y
    selectors = make_fake_selectors([["feat_a"]] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    with pytest.raises(TypeError):
        enfs.select(X=[[1, 2], [3, 4]], y=y, k=1)


def test_invalid_y_type_rejected(sample_X_y):
    X, _ = sample_X_y
    selectors = make_fake_selectors([["feat_a"]] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    with pytest.raises(TypeError):
        enfs.select(X=X, y=[0, 1, 0, 1, 0, 1], k=1)


def test_invalid_k_rejected(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    with pytest.raises(ValueError):
        enfs.select(X=X, y=y, k=0)


def test_k_exceeding_columns_rejected(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    with pytest.raises(ValueError):
        enfs.select(X=X, y=y, k=X.shape[1] + 1)


def test_mismatched_row_counts_rejected(sample_X_y):
    X, _ = sample_X_y
    mismatched_y = pd.Series([0, 1])
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)
    with pytest.raises(ValueError):
        enfs.select(X=X, y=mismatched_y, k=1)


# ---------------------------------------------------------------------
# Selector integration (still using fakes - verifies EnFS's own wiring)
# ---------------------------------------------------------------------

def test_all_8_selectors_are_called(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)

    enfs.select(X, y, k=2)

    for fake in selectors:
        assert len(fake.call_log) == 1


def test_each_selector_receives_same_X_y_k(sample_X_y):
    X, y = sample_X_y
    selectors = make_fake_selectors([list(X.columns)] * 8)
    enfs = EnsembleFeatureSelector(selectors)

    enfs.select(X, y, k=3)

    for fake in selectors:
        call = fake.call_log[0]
        pd.testing.assert_frame_equal(call["X"], X)
        pd.testing.assert_series_equal(call["y"], y)
        assert call["k"] == 3


def test_selector_returned_features_contribute_exactly_one_vote_each(sample_X_y):
    X, y = sample_X_y
    selections = [["feat_a", "feat_b"]] * 1 + [["feat_c"]] * 7
    enfs = EnsembleFeatureSelector(make_fake_selectors(selections))
    details = enfs.get_vote_details(X, y, k=2)
    # feat_a and feat_b each appear in exactly 1 selector's output.
    assert details["vote_counts"]["feat_a"] == 1
    assert details["vote_counts"]["feat_b"] == 1
    assert details["vote_counts"]["feat_c"] == 7


# ---------------------------------------------------------------------
# Integration test with the real 8 selectors
# ---------------------------------------------------------------------

def test_enfs_with_real_selectors_runs_end_to_end():
    import numpy as np
    rng = np.random.RandomState(0)
    n = 40
    y = pd.Series([0] * (n // 2) + [1] * (n // 2))
    strong_signal = np.concatenate([
        rng.uniform(0.0, 0.1, n // 2),
        rng.uniform(0.9, 1.0, n // 2),
    ])
    X = pd.DataFrame({
        "strong_signal": strong_signal,
        "noise_1": rng.uniform(0, 1, n),
        "noise_2": rng.uniform(0, 1, n),
        "noise_3": rng.uniform(0, 1, n),
    })

    real_selectors = [
        ANOVASelector(),
        ChiSquaredSelector(),
        LassoSelector(),
        LogisticL1Selector(),
        RandomForestSelector(),
        RFESelector(),
        PearsonCorrelationSelector(),
        MutualInformationSelector(),
    ]
    enfs = EnsembleFeatureSelector(real_selectors)

    result = enfs.select(X, y, k=2)

    assert isinstance(result, list)
    assert len(result) == 2
    assert set(result).issubset(set(X.columns))
    assert "strong_signal" in result