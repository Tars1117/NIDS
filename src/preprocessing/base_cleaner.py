"""
base_cleaner.py

Defines the shared "contract" that every dataset-specific cleaner must follow.
Based on the preprocessing methodology described in Section IV-B of the paper:
Das et al., "Network Intrusion Detection and Comparative Analysis using
Ensemble Machine Learning and Feature Selection," IEEE TNSM 2022.
"""

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class BaseCleaner(ABC):
    """
    Abstract base class for all dataset cleaners (NSL-KDD, UNSW-NB15, CICIDS2017).

    Every subclass MUST implement:
        - load_raw()
        - clean()
        - encode()

    Every subclass automatically SHARES (inherits, does not need to reimplement):
        - scale()
        - balance()
        - run_all()
    because these steps are identical across all three datasets per the paper.
    """

    DEFAULT_RANDOM_STATE = 42

    def __init__(self, dataset_name: str, raw_data_path: str):
        self.dataset_name = dataset_name
        self.raw_data_path = raw_data_path
        self.data: pd.DataFrame | None = None

    @abstractmethod
    def load_raw(self) -> pd.DataFrame:
        """
        Load the raw dataset file(s) from disk into a pandas DataFrame.
        Must be implemented per dataset, since file formats differ.
        """
        raise NotImplementedError

    @abstractmethod
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply dataset-specific cleaning rules (paper Section IV-B).
        Must be implemented per dataset.
        """
        raise NotImplementedError

    @abstractmethod
    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert non-numeric (categorical/label) columns into numeric form.
        Must be implemented per dataset.
        """
        raise NotImplementedError

    def scale(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        scaler: MinMaxScaler | None = None,
    ) -> tuple[pd.DataFrame, MinMaxScaler]:
        """
        Apply MinMax scaling (0 to 1) to the given feature columns.

        Paper (Section IV-B): "we use the MinMax scaling technique that
        fits the wide range of values within a scale ranging from 0 to 1."
        Stated identically for all three datasets - implemented once here
        and shared (inherited) by every dataset-specific cleaner.

        If `scaler` is None: fits a NEW MinMaxScaler on this DataFrame and
        transforms it. Use this for the TRAINING split only.

        If a fitted `scaler` is passed in: only TRANSFORMS this DataFrame
        (no re-fitting). Use this for the TEST split, so test data never
        influences the scaling parameters (avoids data leakage).

        Returns (scaled_df_copy, scaler_used).
        """
        df_scaled = df.copy()

        if scaler is None:
            scaler = MinMaxScaler()
            df_scaled[feature_columns] = scaler.fit_transform(df[feature_columns])
        else:
            df_scaled[feature_columns] = scaler.transform(df[feature_columns])

        return df_scaled, scaler

    def balance(
        self,
        df: pd.DataFrame,
        label_column: str,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> pd.DataFrame:
        """
        Balance classes by undersampling the majority class down to the
        minority class's row count.

        Paper (Section IV-B): "we first chose the data type (benign or
        attack) with the minimum count of data instances... Using this
        minimum count, we have taken almost the same amount of normal
        (benign) and anomalous (attack) data instances to prepare a
        balanced training set."

        `label_column` must contain the binary target (0/1) produced by
        encode(). Sampling and the final shuffle both use `random_state`
        for reproducibility. Returns a new, balanced, shuffled DataFrame.
        """
        counts = df[label_column].value_counts()
        minority_count = counts.min()

        balanced_parts = []
        for class_value in counts.index:
            class_subset = df[df[label_column] == class_value]
            sampled = class_subset.sample(n=minority_count, random_state=random_state)
            balanced_parts.append(sampled)

        balanced_df = pd.concat(balanced_parts, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

        return balanced_df

    def run_all(self) -> pd.DataFrame:
        """
        Orchestrates the shared preprocessing sequence:
        load_raw -> clean -> encode.

        This method does NOT need to be overridden by subclasses - it
        works the same way regardless of which dataset it's running on,
        because load_raw/clean/encode are each dataset's own implementation
        of these required steps (polymorphism via inheritance).

        Balancing, splitting, and scaling are NOT included here since
        their exact sequencing can differ per dataset (see each dataset's
        own preprocessing specification / orchestration method, e.g.
        CICIDS2017Cleaner.prepare_train_test()).
        """
        df = self.load_raw()
        df = self.clean(df)
        df = self.encode(df)
        self.data = df
        return df