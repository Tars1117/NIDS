"""
random_forest.py

Random Forest feature importance - feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "Random Forest" as one
of the nine feature-selection methods in their EnFS approach. The paper
does NOT specify Random Forest hyperparameters for this feature-
selection use - those are this project's own implementation decisions,
documented below.

IMPORTANT DISTINCTION FROM A DIFFERENT, SEPARATE COMPONENT:
Random Forest is used HERE only as a feature-IMPORTANCE-RANKING tool.
It is NOT one of the paper's five individual classifiers in Table III
(LR/DT/NB/NN/SVM) used later in the SupEnML classification stage - that
is a distinct, not-yet-implemented component of this project. This
selector's RandomForestClassifier is fit solely to extract
feature_importances_ and is discarded afterward; it plays no role in
final intrusion classification.

This selector is part of this project's explicit 8-method reproducible
EnFS variant (the paper's ninth method, SFPR, was found to be
unreproducible from available sources; this method is not a substitute
for SFPR).

FIXED CONFIGURATION (implementation decisions for this project, NOT
paper-specified):
    n_estimators=100   - number of trees; sklearn's own default,
                         fixed and documented explicitly.
    random_state=42    - this project's standing convention, required
                         here because Random Forest's bootstrap
                         sampling and per-split feature subsampling are
                         genuinely stochastic without it.
    n_jobs=-1          - parallelizes tree building across available
                         CPU cores; does not affect the result, only
                         training speed.
All other RandomForestClassifier parameters are left at scikit-learn's
defaults, per this project's preference to avoid unnecessary tuning.

FEATURE IMPORTANCE:
Uses model.feature_importances_ (Gini importance / mean decrease in
impurity), scikit-learn's standard output for this purpose. Higher
importance = higher rank = selected first.

SCALING:
This selector assumes X is already numerically preprocessed (this
project's pipeline uses MinMaxScaler upstream). No scaling is applied
here - Random Forest's split-based importance is not scale-sensitive
in principle, but no additional transformation is performed regardless,
consistent with every other selector in this project.

EDGE CASE HANDLING (implementation decision, not paper-specified):
A feature that is never used in any split (e.g. a constant feature,
which provides no valid split point) receives an importance of exactly
0.0 from scikit-learn - this is scikit-learn's own behavior, not a
special case handled here. For defensiveness, any non-finite importance
value (NaN or +/-inf), should one ever occur, is also treated as the
lowest possible rank, using the same pattern as every other selector
in this project.

Ties (including the natural 0.0-importance case for multiple
uninformative/constant features) are broken deterministically using
original column order (earlier column in X wins the tie). No
additional randomness beyond the documented random_state is introduced.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.feature_selection.base_selector import BaseSelector


class RandomForestSelector(BaseSelector):
    """
    Feature selector using Random Forest feature importance
    (mean decrease in impurity, via feature_importances_).

    Named in Das et al. 2022, Section IV-C, as one of the nine
    feature-selection methods. Used here solely for importance ranking,
    not as a classifier - see module docstring for the fixed, documented
    configuration.
    """

    N_ESTIMATORS = 100
    RANDOM_STATE = 42
    N_JOBS = -1

    def __init__(self):
        super().__init__(method_name="Random Forest")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features by descending Random Forest feature
        importance.

        See module docstring for the fixed configuration, non-finite-
        importance handling, and tie-breaking rules.
        """
        self._validate_inputs(X, y, k)

        model = RandomForestClassifier(
            n_estimators=self.N_ESTIMATORS,
            random_state=self.RANDOM_STATE,
            n_jobs=self.N_JOBS,
        )
        model.fit(X, y)

        importances = model.feature_importances_

        # Non-finite importances (not expected from sklearn in normal
        # use, but handled defensively for consistency with every other
        # selector in this project) are treated as the lowest rank.
        rank_keys = np.where(np.isfinite(importances), importances, -np.inf)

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