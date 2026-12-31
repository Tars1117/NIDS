"""
anova.py

ANOVA F-test feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "Anova" as one of the
nine feature-selection methods in their EnFS approach. The paper does
NOT specify implementation details (library, exact statistic variant,
or handling of edge cases) - those are this project's own implementation
decisions, documented below and in-line.

IMPLEMENTATION DECISION (not paper-specified):
Uses sklearn.feature_selection.f_classif, the standard one-way ANOVA
F-test for classification. Higher F-statistic indicates a stronger
relationship between a feature and the target class, and is used here
as the ranking criterion (higher = more important = selected first).

EDGE CASE HANDLING (implementation decision, not paper-specified):
A zero-variance (constant) feature can produce a non-finite F-statistic
(NaN) from f_classif, since the underlying computation involves a
division that is undefined in that case. To keep ranking deterministic
and prevent such a feature from being incorrectly treated as the most
important, any non-finite F-statistic (NaN or +/-inf) is treated as the
lowest possible rank for selection purposes. This is a conservative,
explicit choice - not a paper requirement.

Ties (two features with identical F-statistics) are broken
deterministically using the original column order (earlier column in X
wins the tie). No randomness is introduced anywhere in this module.

This selector expects X to already contain only numeric feature columns,
fully preprocessed (cleaned/encoded/scaled) upstream. It performs no
cleaning or encoding of its own.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

from src.feature_selection.base_selector import BaseSelector


class ANOVASelector(BaseSelector):
    """
    Feature selector using the ANOVA F-test (sklearn's f_classif).

    Named in Das et al. 2022, Section IV-C, as one of the nine
    feature-selection methods. Implementation details below are this
    project's own decisions, not paper-specified.
    """

    def __init__(self):
        super().__init__(method_name="ANOVA")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features by descending ANOVA F-statistic.

        See module docstring for edge-case handling (non-finite
        F-statistics, tie-breaking) and for what is paper-specified
        versus an implementation decision.
        """
        self._validate_inputs(X, y, k)

        f_statistics, _p_values = f_classif(X, y)

        # Non-finite F-statistics (e.g. NaN from a zero-variance/constant
        # feature) are deterministically treated as the lowest possible
        # rank, per the documented edge-case decision above - they must
        # never be selected ahead of a feature with a real, finite score.
        rank_keys = np.where(
            np.isfinite(f_statistics), f_statistics, -np.inf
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