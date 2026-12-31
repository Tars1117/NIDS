"""
chi_squared.py

Chi-squared feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "Chi-squared" as one of
the nine feature-selection methods in their EnFS approach. The paper
does NOT specify implementation details (library, exact handling of
edge cases, or how non-negativity is enforced) - those are this
project's own implementation decisions, documented below and in-line.

IMPLEMENTATION DECISION (not paper-specified):
Uses sklearn.feature_selection.chi2, the standard chi-squared statistic
for classification. Higher chi-squared statistic indicates a stronger
association between a feature and the target class, and is used here
as the ranking criterion (higher = more important = selected first).

NON-NEGATIVITY REQUIREMENT (not a design choice - a hard mathematical
requirement of the chi-squared test itself):
chi2 is only defined for non-negative feature values (it is based on
a contingency-table-style comparison of observed vs. expected sums per
class). This selector does NOT silently transform, clip, or shift
negative values to make them non-negative - responsibility for ensuring
features are non-negative (e.g. via MinMax scaling to [0,1], already
done by this project's upstream preprocessing) belongs to preprocessing,
not to this selector. If X contains any negative value, select() raises
a ValueError immediately rather than silently altering the data.

EDGE CASE HANDLING (implementation decision, not paper-specified):
Unlike ANOVA's F-statistic, chi2's statistic is mathematically bounded
below by 0 for any well-defined computation - there is no equivalent to
ANOVA's "zero within-class variance produces +infinity" trap. However,
a feature that is zero for every row (sum = 0) produces an undefined
0/0 expected-value computation, which sklearn's chi2 reports as NaN.
As with ANOVASelector, any non-finite chi-squared statistic (NaN or
+/-inf) is treated as the lowest possible rank, so such a feature can
never be incorrectly selected ahead of a feature with a real, finite,
informative score.

Ties (two features with identical chi-squared statistics) are broken
deterministically using the original column order (earlier column in X
wins the tie). No randomness is introduced anywhere in this module.

This selector expects X to already contain only numeric, non-negative,
fully preprocessed feature columns. It performs no cleaning, encoding,
or scaling of its own.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2

from src.feature_selection.base_selector import BaseSelector


class ChiSquaredSelector(BaseSelector):
    """
    Feature selector using the Chi-squared statistic (sklearn's chi2).

    Named in Das et al. 2022, Section IV-C, as one of the nine
    feature-selection methods. Implementation details below are this
    project's own decisions, not paper-specified.
    """

    def __init__(self):
        super().__init__(method_name="Chi-Squared")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features by descending chi-squared statistic.

        Raises
        ------
        ValueError
            If any value in X is negative. Chi-squared feature selection
            is mathematically undefined for negative inputs; this
            selector does not silently transform the data to make it
            non-negative - that responsibility belongs to preprocessing.

        See module docstring for non-finite-statistic handling and
        tie-breaking rules, and for what is paper-specified versus an
        implementation decision.
        """
        self._validate_inputs(X, y, k)

        if (X.to_numpy() < 0).any():
            raise ValueError(
                "Chi-Squared feature selection requires non-negative "
                "features. X contains negative value(s). Preprocessing "
                "(e.g. MinMax scaling) is responsible for ensuring "
                "non-negativity before features reach this selector - "
                "ChiSquaredSelector does not transform input data."
            )

        chi2_statistics, _p_values = chi2(X, y)

        # Non-finite chi-squared statistics (e.g. NaN from an all-zero
        # feature) are deterministically treated as the lowest possible
        # rank, per the documented edge-case decision above.
        rank_keys = np.where(
            np.isfinite(chi2_statistics), chi2_statistics, -np.inf
        )

        column_names = list(X.columns)

        # Deterministic ranking: primary key = descending rank_key,
        # tie-break = ascending original column index (earlier column
        # wins ties). No randomness anywhere in this sort.
        ranked_indices = sorted(
            range(len(column_names)),
            key=lambda i: (-rank_keys[i], i),
        )

        top_k_indices = ranked_indices[:k]
        selected_features = [column_names[i] for i in top_k_indices]

        return selected_features