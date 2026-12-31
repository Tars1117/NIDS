"""
cicids2017_cleaner.py

Implements CICIDS2017-specific preprocessing per the approved CICIDS2017
Preprocessing Specification (paper Sections IV-A/IV-B, cross-checked
against the real 8-file dataset structure confirmed via read-only audit).

Raw CSV files in data/raw/cicids2017/ are only ever opened in read-only
mode - this module never writes to them.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing.base_cleaner import BaseCleaner


class CICIDS2017Cleaner(BaseCleaner):
    """
    Cleaner for the CICIDS2017 dataset (8 raw CSV files, pooled together
    since the dataset has no pre-existing train/test split - paper
    Section IV-A).
    """

    RAW_FILENAMES = [
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
    ]

    LABEL_COLUMN = "Label"                 # after whitespace stripping
    BENIGN_VALUE = "BENIGN"
    BINARY_LABEL_COLUMN = "Label_binary"
    ORIGINAL_LABEL_COLUMN = "Label_original"

    TEST_SIZE = 0.25  # paper Section IV-B: CICIDS2017 uses a 75/25 split

    def __init__(self, raw_data_dir: str):
        super().__init__(dataset_name="cicids2017", raw_data_path=raw_data_dir)

    # ------------------------------------------------------------------
    # Required abstract methods (from BaseCleaner)
    # ------------------------------------------------------------------

    def load_raw(self) -> pd.DataFrame:
        """
        Reads all 8 raw CICIDS2017 CSV files and concatenates them into
        one combined DataFrame. Opened strictly in read-only mode via
        pandas.read_csv - nothing is written back to disk.
        """
        frames = []
        for filename in self.RAW_FILENAMES:
            filepath = os.path.join(self.raw_data_path, filename)
            if not os.path.exists(filepath):
                raise FileNotFoundError(
                    f"Expected CICIDS2017 raw file not found: {filepath}"
                )
            frame = pd.read_csv(filepath, low_memory=False)
            frames.append(frame)

        combined = pd.concat(frames, ignore_index=True)
        return combined

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        CICIDS2017-specific cleaning per paper Section IV-B:
          - strip the leading space from feature/column names
          - replace +inf/-inf with NaN
          - drop rows containing NaN (covers the paper's 'inf' removal
            rule and the real NaN values confirmed by our audit,
            concentrated in 'Flow Bytes/s' and 'Flow Packets/s')
        """
        df = df.copy()

        # Paper: "the single space before each of the feature names was stripped"
        df.columns = df.columns.str.strip()

        # Paper: "remove the rows containing ',' or 'inf' values"
        numeric_cols = df.select_dtypes(include="number").columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

        rows_before = len(df)
        df = df.dropna().reset_index(drop=True)
        rows_after = len(df)

        print(
            f"[CICIDS2017Cleaner.clean] Dropped {rows_before - rows_after} rows "
            f"containing NaN/inf ({rows_before} -> {rows_after} rows)."
        )

        return df

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Converts the multi-class Label column into a binary target:
            Label == 'BENIGN'  -> 0
            Label != 'BENIGN'  -> 1
        The original multi-class label is preserved separately
        (Label_original) rather than discarded.
        """
        df = df.copy()

        if self.LABEL_COLUMN not in df.columns:
            raise KeyError(
                f"Expected label column '{self.LABEL_COLUMN}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        df[self.ORIGINAL_LABEL_COLUMN] = df[self.LABEL_COLUMN]
        df[self.BINARY_LABEL_COLUMN] = (df[self.LABEL_COLUMN] != self.BENIGN_VALUE).astype(int)
        df = df.drop(columns=[self.LABEL_COLUMN])

        return df

    # ------------------------------------------------------------------
    # CICIDS2017-specific orchestration: balance -> split -> scale
    # ------------------------------------------------------------------

    def prepare_train_test(self, random_state: int = BaseCleaner.DEFAULT_RANDOM_STATE) -> dict:
        """
        Runs the full CICIDS2017 preprocessing sequence and returns the
        prepared data IN MEMORY. Nothing is written to disk here -
        artifact/file saving is a separate, explicitly confirmed step.

        Sequence (per approved specification):
            1. load_raw + clean + encode  (inherited run_all())
            2. balance (undersample majority class to minority count)
            3. split 75% train / 25% test (stratified)
            4. scale: fit MinMaxScaler on TRAIN only, transform TEST
               with that same fitted scaler (no data leakage)
        """
        full_df = self.run_all()

        balanced_df = self.balance(
            full_df, label_column=self.BINARY_LABEL_COLUMN, random_state=random_state
        )

        feature_columns = [
            col for col in balanced_df.columns
            if col not in (self.BINARY_LABEL_COLUMN, self.ORIGINAL_LABEL_COLUMN)
        ]

        train_df, test_df = train_test_split(
            balanced_df,
            test_size=self.TEST_SIZE,
            stratify=balanced_df[self.BINARY_LABEL_COLUMN],
            random_state=random_state,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        train_scaled, fitted_scaler = self.scale(train_df, feature_columns, scaler=None)
        test_scaled, _ = self.scale(test_df, feature_columns, scaler=fitted_scaler)

        return {
            "train_df": train_scaled,
            "test_df": test_scaled,
            "scaler": fitted_scaler,
            "feature_columns": feature_columns,
        }