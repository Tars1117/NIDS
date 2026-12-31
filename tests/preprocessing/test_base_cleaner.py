"""
test_base_cleaner.py

Tests for the shared BaseCleaner logic (scale() and balance()).
Uses a minimal concrete dummy subclass since BaseCleaner is abstract.
Only synthetic, small in-memory DataFrames are used - no real datasets.
"""

import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.preprocessing.base_cleaner import BaseCleaner


class ConcreteTestCleaner(BaseCleaner):
    """
    Minimal concrete subclass used only for testing BaseCleaner's shared
    scale()/balance() methods. Not production code.
    """

    def load_raw(self) -> pd.DataFrame:
        return pd.DataFrame()

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


@pytest.fixture
def cleaner():
    return ConcreteTestCleaner(dataset_name="dummy", raw_data_path="dummy_path")


# ---------------------------------------------------------------------
# scale()
# ---------------------------------------------------------------------

def test_scale_fits_new_scaler_when_none_given(cleaner):
    df = pd.DataFrame({
        "feat_a": [0, 5, 10],
        "feat_b": [100, 150, 200],
    })

    scaled_df, scaler = cleaner.scale(df, feature_columns=["feat_a", "feat_b"], scaler=None)

    assert isinstance(scaler, MinMaxScaler)
    assert scaled_df["feat_a"].min() == pytest.approx(0.0)
    assert scaled_df["feat_a"].max() == pytest.approx(1.0)
    assert scaled_df["feat_b"].min() == pytest.approx(0.0)
    assert scaled_df["feat_b"].max() == pytest.approx(1.0)


def test_scale_reuses_provided_scaler_without_refitting(cleaner):
    train_df = pd.DataFrame({"feat_a": [0, 10]})
    test_df = pd.DataFrame({"feat_a": [20]})  # outside train's min/max range

    _, fitted_scaler = cleaner.scale(train_df, feature_columns=["feat_a"], scaler=None)
    scaled_test_df, returned_scaler = cleaner.scale(
        test_df, feature_columns=["feat_a"], scaler=fitted_scaler
    )

    # scaler must not be refit: same object returned
    assert returned_scaler is fitted_scaler
    # value 20 scaled using TRAIN's 0-10 range -> (20-0)/(10-0) = 2.0
    # (a re-fit scaler would have instead forced this to exactly 1.0)
    assert scaled_test_df["feat_a"].iloc[0] == pytest.approx(2.0)


def test_scale_does_not_hardcode_feature_count(cleaner):
    # Uses an arbitrary column count (3), NOT the real dataset's 78,
    # to confirm scale() is generic and dataset-agnostic.
    df = pd.DataFrame({
        "colA": [1, 2, 3],
        "colB": [10, 20, 30],
        "colC": [-5, 0, 5],
    })

    scaled_df, scaler = cleaner.scale(df, feature_columns=["colA", "colB", "colC"], scaler=None)

    assert list(scaled_df.columns) == ["colA", "colB", "colC"]
    for col in ["colA", "colB", "colC"]:
        assert scaled_df[col].min() == pytest.approx(0.0)
        assert scaled_df[col].max() == pytest.approx(1.0)


# ---------------------------------------------------------------------
# balance()
# ---------------------------------------------------------------------

def test_balance_produces_equal_class_counts(cleaner):
    df = pd.DataFrame({
        "value": list(range(13)),
        "label": [0] * 10 + [1] * 3,
    })

    balanced_df = cleaner.balance(df, label_column="label", random_state=42)

    counts = balanced_df["label"].value_counts().to_dict()
    assert counts == {0: 3, 1: 3}
    assert len(balanced_df) == 6


def test_balance_is_reproducible_with_same_random_state(cleaner):
    df = pd.DataFrame({
        "value": list(range(20)),
        "label": [0] * 15 + [1] * 5,
    })

    result_1 = cleaner.balance(df, label_column="label", random_state=42)
    result_2 = cleaner.balance(df, label_column="label", random_state=42)

    pd.testing.assert_frame_equal(
        result_1.reset_index(drop=True), result_2.reset_index(drop=True)
    )