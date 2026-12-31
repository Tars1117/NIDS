"""
base_selector.py

Defines the shared contract that every individual feature-selection method
must follow for this project's EnFS implementation.

IMPORTANT - PAPER FIDELITY NOTE:
The Das et al. 2022 paper (Section IV-C) names NINE feature-selection
methods, including one labeled "SFPR" which the paper never defines
(no formula, no algorithm, no citation). After investigation, SFPR was
determined to be unreproducible from available sources. This project
therefore implements an 8-METHOD VARIANT of the paper's EnFS approach:
ANOVA, Chi-squared, LASSO, Logistic Regression L1, Random Forest, RFE,
Pearson Correlation, and Mutual Information. This is an explicitly
documented implementation limitation, not a claim of exact reproduction
of the paper's nine-method design.

This base class itself defines ONLY the shared interface/contract and
common input validation - it contains NO feature-ranking logic specific
to any individual method (that belongs in each method's own subclass,
implemented in later steps).
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseSelector(ABC):
    """
    Abstract base class for all individual feature-selection methods
    used in this project's EnFS implementation.

    Every subclass MUST implement:
        - select(X, y, k) -> list[str]

    `select()` must return the names of the top-k features according to
    that method's own ranking criterion, as a list of column name strings,
    in ranked order (best first).
    """

    def __init__(self, method_name: str):
        self.method_name = method_name

    def _validate_inputs(self, X: pd.DataFrame, y: pd.Series, k: int) -> None:
        """
        Shared input validation, common to every feature-selection method
        regardless of its internal ranking logic.

        Checks performed:
            - X must be a pandas DataFrame
            - y must be a pandas Series
            - X and y must have the same number of rows
            - k must be a positive integer
            - k must not exceed the number of available feature columns
            - X must not be empty (no rows or no columns)

        Raises ValueError or TypeError with a clear message on failure.
        This method does NOT select anything - it only validates.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be a pandas DataFrame, got {type(X)}")

        if not isinstance(y, pd.Series):
            raise TypeError(f"y must be a pandas Series, got {type(y)}")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(
                f"X must not be empty. Got shape {X.shape}."
            )

        if len(X) != len(y):
            raise ValueError(
                f"X and y must have the same number of rows. "
                f"Got X: {len(X)} rows, y: {len(y)} rows."
            )

        if not isinstance(k, (int, np.integer)):
            raise TypeError(f"k must be an integer, got {type(k)}")

        if k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}")

        if k > X.shape[1]:
            raise ValueError(
                f"k ({k}) cannot exceed the number of available feature "
                f"columns ({X.shape[1]})."
            )

    @abstractmethod
    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features according to this method's own ranking
        criterion.

        Parameters
        ----------
        X : pd.DataFrame
            Feature columns only (no label column). Expected to already be
            cleaned/encoded/scaled by the preprocessing stage - this method
            does not perform any additional cleaning.
        y : pd.Series
            Binary target (0/1), aligned by row with X.
        k : int
            Number of top features to select. Must be a positive integer
            not exceeding the number of columns in X.

        Returns
        -------
        list[str]
            The names of the top-k selected feature columns, in ranked
            order (best/most important first). Must be implemented by
            each concrete subclass - ranking logic is method-specific
            and is NOT implemented here in the base class.
        """
        raise NotImplementedError