"""
mutual_information.py

Mutual Information feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "Mutual Information" as
one of the nine feature-selection methods in their EnFS approach. The
paper does NOT specify any parameters for this method (estimator
settings, number of neighbors, random state) - these are all this
project's own implementation decisions, documented below.

This selector is part of this project's explicit 8-method reproducible
EnFS variant (the paper's ninth method, SFPR, was found to be
unreproducible from available sources; this method is not a substitute
for SFPR).

IMPLEMENTATION DECISION (not paper-specified):
Uses sklearn.feature_selection.mutual_info_classif, scikit-learn's
standard k-nearest-neighbor-based mutual information estimator for a
classification target. Higher MI score indicates stronger statistical
dependence (linear or nonlinear) between a feature and the target, and
is used here as the ranking criterion (higher = more important =
selected first).

REPRODUCIBILITY (not paper-specified):
mutual_info_classif's internal k-NN-based estimator adds small random
noise to feature values to break ties during its neighbor-distance
computation - this makes it NON-deterministic unless a random_state is
fixed. This selector therefore always passes random_state=42 (this
project's standing convention), with no reliance on sklearn's own
default behavior. All other mutual_info_classif parameters are left at
scikit-learn's defaults, per this project's preference to avoid
unnecessary tuning not specified by the paper.

SCALING:
This selector assumes X is already numerically preprocessed (this
project's pipeline uses MinMaxScaler upstream). No scaling is applied
here.

EDGE CASE HANDLING (implementation decision, not paper-specified):
mutual_info_classif's scores are mathematically non-negative and, in
ordinary use, always finite - a non-finite score is not expected to
occur naturally with this project's real, cleaned, scaled feature data.
For defensiveness and consistency with every other selector in this
project (ANOVA, Chi-squared, Random Forest, Pearson), any non-finite
score (NaN or +/-inf), should one ever occur, is still treated as the
lowest possible rank rather than being allowed to produce unstable
ordering.

Ties (including the case of two features with identical MI scores -
e.g. duplicate columns - and any non-finite-score ties) are broken
deterministically using original column order (earlier column in X
wins the tie). No randomness beyond the documented random_state is
introduced anywhere in this module.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.feature_selection.base_selector import BaseSelector


class MutualInformationSelector(BaseSelector):
    """
    Feature selector using mutual information between each feature and
    the binary target (sklearn's mutual_info_classif).

    Named in Das et al. 2022, Section IV-C, as one of the nine
    feature-selection methods. Implementation details below (estimator
    choice, fixed random_state, non-finite handling, tie-breaking) are
    this project's own decisions, not paper-specified.
    """

    RANDOM_STATE = 42

    def __init__(self):
        super().__init__(method_name="Mutual Information")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features by descending mutual information
        score with y.

        See module docstring for the fixed random_state requirement,
        non-finite-score handling, and tie-breaking rules.
        """
        self._validate_inputs(X, y, k)

        mi_scores = mutual_info_classif(X, y, random_state=self.RANDOM_STATE)

        # Non-finite scores (not expected in ordinary use, but handled
        # defensively for consistency with every other selector in this
        # project) are treated as the lowest possible rank.
        rank_keys = np.where(np.isfinite(mi_scores), mi_scores, -np.inf)

        column_names = list(X.columns)

        # Deterministic ranking: primary key = descending rank_key,
        # tie-break = ascending original column index (earlier column
        # wins ties). No randomness beyond the fixed random_state above.
        ranked_indices = sorted(
            range(len(column_names)),
            key=lambda i: (-rank_keys[i], i),
        )

        top_k_indices = ranked_indices[:k]
        selected_features = [column_names[i] for i in top_k_indices]

        return selected_features