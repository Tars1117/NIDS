"""
test_cicids2017_cleaner.py

Tests for CICIDS2017Cleaner. Uses small synthetic DataFrames and
temporary CSV files (via pytest's tmp_path fixture) only.
The real 2.8-million-row CICIDS2017 dataset is never loaded here.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.preprocessing.cicids2017_cleaner import CICIDS2017Cleaner


def write_temp_csv(tmp_path, filename, df: pd.DataFrame):
    """Helper: writes a small DataFrame to a temporary CSV file and returns its path."""
    filepath = tmp_path / filename
    df.to_csv(filepath, index=False)
    return filepath


@pytest.fixture
def cleaner(tmp_path):
    return CICIDS2017Cleaner(raw_data_dir=str(tmp_path))


@pytest.fixture
def sample_cicids_df():
    """
    Small synthetic DataFrame mimicking CICIDS2017's real shape:
    numeric feature columns with leading-space names, a leading-space
    label column, mixed BENIGN/attack values, a planted NaN, and a
    planted +inf value.
    """
    return pd.DataFrame({
        " Flow Duration": [100, 200, np.nan, 400, 500, 600],
        " Total Fwd Packets": [1, 2, 3, np.inf, 5, 6],
        " Label": ["BENIGN", "DDoS", "BENIGN", "PortScan", "BENIGN", "DDoS"],
    })


# ---------------------------------------------------------------------
# clean()
# ---------------------------------------------------------------------

def test_clean_strips_leading_whitespace_from_columns(cleaner, sample_cicids_df):
    cleaned = cleaner.clean(sample_cicids_df)
    assert "Flow Duration" in cleaned.columns
    assert "Total Fwd Packets" in cleaned.columns
    assert "Label" in cleaned.columns
    assert not any(col.startswith(" ") for col in cleaned.columns)


def test_clean_removes_rows_with_inf(cleaner, sample_cicids_df):
    cleaned = cleaner.clean(sample_cicids_df)
    numeric_cols = cleaned.select_dtypes(include="number").columns
    assert not np.isinf(cleaned[numeric_cols].to_numpy()).any()


def test_clean_removes_rows_with_nan(cleaner, sample_cicids_df):
    cleaned = cleaner.clean(sample_cicids_df)
    assert not cleaned.isna().any().any()


def test_clean_does_not_mutate_input_dataframe(cleaner, sample_cicids_df):
    original_columns = list(sample_cicids_df.columns)
    original_row_count = len(sample_cicids_df)

    cleaner.clean(sample_cicids_df)

    assert list(sample_cicids_df.columns) == original_columns
    assert len(sample_cicids_df) == original_row_count


# ---------------------------------------------------------------------
# encode()
# ---------------------------------------------------------------------

def test_encode_maps_benign_to_zero_and_others_to_one(cleaner):
    df = pd.DataFrame({
        "Flow Duration": [100, 200, 300, 400],
        "Label": ["BENIGN", "DDoS", "PortScan", "BENIGN"],
    })

    encoded = cleaner.encode(df)

    assert encoded["Label_binary"].tolist() == [0, 1, 1, 0]


def test_encode_preserves_original_label_column(cleaner):
    df = pd.DataFrame({
        "Flow Duration": [100, 200],
        "Label": ["BENIGN", "Web Attack"],
    })

    encoded = cleaner.encode(df)

    assert encoded["Label_original"].tolist() == ["BENIGN", "Web Attack"]


def test_encode_raises_if_label_column_missing(cleaner):
    df = pd.DataFrame({"Flow Duration": [100, 200]})

    with pytest.raises(KeyError):
        cleaner.encode(df)


# ---------------------------------------------------------------------
# load_raw()
# ---------------------------------------------------------------------

def test_load_raw_concatenates_multiple_files(tmp_path):
    df_a = pd.DataFrame({" Flow Duration": [1, 2], " Label": ["BENIGN", "DDoS"]})
    df_b = pd.DataFrame({" Flow Duration": [3, 4, 5], " Label": ["BENIGN", "BENIGN", "PortScan"]})

    write_temp_csv(tmp_path, CICIDS2017Cleaner.RAW_FILENAMES[0], df_a)
    write_temp_csv(tmp_path, CICIDS2017Cleaner.RAW_FILENAMES[1], df_b)

    # load_raw() expects ALL RAW_FILENAMES to exist - write minimal
    # empty-but-valid files for the remaining expected filenames.
    for filename in CICIDS2017Cleaner.RAW_FILENAMES[2:]:
        write_temp_csv(tmp_path, filename, pd.DataFrame({" Flow Duration": [], " Label": []}))

    cleaner = CICIDS2017Cleaner(raw_data_dir=str(tmp_path))
    combined = cleaner.load_raw()

    assert len(combined) == 5  # only df_a (2 rows) and df_b (3 rows) have real data
    assert " Label" in combined.columns


def test_load_raw_raises_on_missing_file(tmp_path):
    # Directory is empty - first expected filename is missing.
    cleaner = CICIDS2017Cleaner(raw_data_dir=str(tmp_path))

    with pytest.raises(FileNotFoundError):
        cleaner.load_raw()


# ---------------------------------------------------------------------
# prepare_train_test()
# ---------------------------------------------------------------------

@pytest.fixture
def full_synthetic_cleaner(tmp_path):
    """
    Writes one small, valid synthetic CSV per expected RAW_FILENAMES entry
    (5 rows each, 40 rows total: 24 BENIGN / 16 attack), so
    prepare_train_test() can run its full sequence without touching any
    real CICIDS2017 data. The 24/16 split makes balancing produce exactly
    16+16=32 rows, and a 75/25 stratified split of that gives exact,
    deterministic counts (train=24 [12/12], test=8 [4/4]).
    """
    label_pattern = ["BENIGN", "DDoS", "BENIGN", "DDoS", "BENIGN"]  # 3 BENIGN, 2 DDoS per file

    for i, filename in enumerate(CICIDS2017Cleaner.RAW_FILENAMES):
        df = pd.DataFrame({
            " Flow Duration": np.arange(5) + (i * 100),
            " Total Fwd Packets": np.arange(5) + (i * 10),
            " Label": label_pattern,
        })
        write_temp_csv(tmp_path, filename, df)

    return CICIDS2017Cleaner(raw_data_dir=str(tmp_path))


def test_prepare_train_test_split_is_75_25(full_synthetic_cleaner):
    result = full_synthetic_cleaner.prepare_train_test(random_state=42)
    assert len(result["train_df"]) == 24
    assert len(result["test_df"]) == 8


def test_prepare_train_test_split_is_stratified(full_synthetic_cleaner):
    result = full_synthetic_cleaner.prepare_train_test(random_state=42)
    train_counts = result["train_df"]["Label_binary"].value_counts().to_dict()
    test_counts = result["test_df"]["Label_binary"].value_counts().to_dict()

    assert train_counts == {0: 12, 1: 12}
    assert test_counts == {0: 4, 1: 4}


def test_prepare_train_test_scaler_fit_on_train_only(full_synthetic_cleaner):
    result = full_synthetic_cleaner.prepare_train_test(random_state=42)
    scaler = result["scaler"]
    train_df = result["train_df"]
    test_df = result["test_df"]

    # MinMaxScaler records how many samples it was fit on via n_samples_seen_.
    # If the scaler were (incorrectly) fit on train+test combined, this
    # count would equal the full balanced size (32), not just train (24).
    # This is the concrete evidence that scaling happened AFTER the split,
    # using train data only - the data-leakage-prevention guarantee.
    assert scaler.n_samples_seen_ == len(train_df)
    assert scaler.n_samples_seen_ != len(train_df) + len(test_df)


def test_prepare_train_test_returns_expected_keys_and_types(full_synthetic_cleaner):
    result = full_synthetic_cleaner.prepare_train_test(random_state=42)

    assert set(result.keys()) == {"train_df", "test_df", "scaler", "feature_columns"}
    assert isinstance(result["train_df"], pd.DataFrame)
    assert isinstance(result["test_df"], pd.DataFrame)
    assert isinstance(result["scaler"], MinMaxScaler)
    assert isinstance(result["feature_columns"], list)


def test_prepare_train_test_feature_columns_excludes_label_columns(full_synthetic_cleaner):
    result = full_synthetic_cleaner.prepare_train_test(random_state=42)
    feature_columns = result["feature_columns"]

    assert "Label_binary" not in feature_columns
    assert "Label_original" not in feature_columns