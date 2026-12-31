"""Ens_MV: unweighted hard-label majority vote across the stage-1 prediction columns.

[OUR DECISION] The paper names Ens_MV (Table III: hyperparameters "none") but does not
define the voting rule. We implement unweighted hard-label majority voting over the five
stage-1 prediction columns. No probability voting. This is NOT claimed to be the paper's rule.

Tie handling is not specified by the paper. With an odd number of 0/1 voters a tie cannot
occur, so an even number of columns is rejected rather than inventing a tie-break rule.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class MajorityVoteClassifier(ClassifierMixin, BaseEstimator):
    """Predict 1 (attack) when more than half of the 0/1 input columns are 1."""

    def fit(self, X, y=None):
        arr = self._validate(X)
        self.n_features_in_ = arr.shape[1]
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        arr = self._validate(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} columns, got {arr.shape[1]}")
        return (2 * arr.sum(axis=1) > arr.shape[1]).astype(int)

    @staticmethod
    def _validate(X) -> np.ndarray:
        arr = np.asarray(X)
        if arr.ndim != 2 or arr.shape[1] < 1:
            raise ValueError("X must be 2-D with at least one column")
        if arr.shape[1] % 2 == 0:
            raise ValueError(
                "Majority voting needs an odd number of columns; the paper specifies no tie rule."
            )
        if not np.isin(arr, (0, 1)).all():
            raise ValueError("Majority voting expects hard 0/1 labels only")
        return arr.astype(int)
