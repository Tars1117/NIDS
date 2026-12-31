"""
lasso.py

LASSO (L1-regularized linear regression) feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "LASSO" as one of the
nine feature-selection methods in their EnFS approach, grouped generally
among embedded-type methods (Section I). The paper does NOT specify any
LASSO hyperparameters (regularization strength, solver, convergence
settings) - those are this project's own implementation decisions,
documented below and in-line. This selector is part of this project's
explicit 8-method reproducible EnFS variant (the paper's ninth method,
SFPR, was found to be unreproducible from available sources - see
project documentation; this LASSO implementation is NOT a substitute
for SFPR).

IMPLEMENTATION DECISION (not paper-specified):
Uses sklearn.linear_model.Lasso. Feature importance is defined as the
absolute value of each feature's fitted coefficient - a standard,
widely-used interpretation for L1-regularized linear models, where
LASSO's regularization drives less-informative features' coefficients
toward exactly zero. Higher |coefficient| = higher rank = selected
first.

FIXED CONFIGURATION (not paper-specified, chosen for reproducibility):
    alpha=0.01        - regularization strength. A fixed, documented
                         value rather than relying on sklearn's
                         undocumented-to-this-project default, so that
                         results do not silently change if sklearn's
                         own default changes across versions.
    max_iter=10000     - raised well above sklearn's default (1000) to
                         reduce the chance of ConvergenceWarning on
                         larger real feature sets, without changing the
                         optimization objective itself.
    selection='cyclic' - sklearn's default coordinate-descent order.
                         'cyclic' iterates features in a fixed,
                         deterministic order (unlike 'random', which
                         requires a random_state and shuffles the
                         iteration order). Chosen explicitly here for
                         determinism without needing to manage a random
                         seed for this method.
No random_state is needed or accepted by this selector, since the
chosen configuration (selection='cyclic') is fully deterministic.

SCALING:
This selector assumes X is already numerically preprocessed and scaled
(this project's pipeline uses MinMaxScaler upstream). It does NOT apply
any additional scaling internally - LASSO's regularization is scale-
sensitive, so re-scaling here would silently change results depending
on what scaling (if any) was already applied upstream, which is exactly
the kind of silent assumption this project avoids.

EDGE CASE HANDLING (implementation decision, not paper-specified):
If LASSO drives a coefficient to exactly 0.0 (its intended behavior for
uninformative/redundant features), that feature's importance is 0.0 -
naturally the lowest possible rank, with no special-casing needed. If
ALL coefficients happen to be exactly zero (e.g. alpha too large for a
given dataset, or a genuinely unpredictive feature set), every feature
ties at importance 0.0, and the existing deterministic tie-break
(original column order) governs the resulting order - this is
documented explicitly as expected, not an error condition.

Ties (any two features with identical |coefficient|, including the
all-zero case above) are broken deterministically using the original
column order (earlier column in X wins the tie). No randomness is
introduced anywhere in this module.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

from src.feature_selection.base_selector import BaseSelector


class LassoSelector(BaseSelector):
    """
    Feature selector using LASSO (L1-regularized linear regression)
    coefficient magnitude.

    Named in Das et al. 2022, Section IV-C, as one of the nine
    feature-selection methods. Implementation details below are this
    project's own decisions, not paper-specified. See module docstring
    for the fixed, documented LASSO configuration.
    """

    ALPHA = 0.01
    MAX_ITER = 10000
    SELECTION = "cyclic"

    def __init__(self):
        super().__init__(method_name="LASSO")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features by descending absolute LASSO
        coefficient magnitude.

        See module docstring for the fixed LASSO configuration, the
        zero-/all-zero-coefficient handling, and tie-breaking rules.
        """
        self._validate_inputs(X, y, k)

        model = Lasso(
            alpha=self.ALPHA,
            max_iter=self.MAX_ITER,
            selection=self.SELECTION,
        )
        model.fit(X, y)

        importances = np.abs(model.coef_)

        column_names = list(X.columns)

        # Deterministic ranking: primary key = descending importance,
        # tie-break = ascending original column index (earlier column
        # wins ties, including the all-zero-coefficient case). No
        # randomness anywhere in this sort.
        ranked_indices = sorted(
            range(len(column_names)),
            key=lambda i: (-importances[i], i),
        )

        top_k_indices = ranked_indices[:k]
        selected_features = [column_names[i] for i in top_k_indices]

        return selected_features