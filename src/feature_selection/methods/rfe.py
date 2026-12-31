"""
rfe.py

Recursive Feature Elimination (RFE) - feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "Recursive Feature
Elimination" as one of the nine feature-selection methods in their
EnFS approach. The paper does NOT specify which base estimator RFE
wraps, nor any of that estimator's hyperparameters, nor RFE's own
step size - these are all this project's own implementation decisions,
documented below. (See this project's earlier EnFS investigation notes:
RFE's base estimator was flagged as a genuine, unresolved gap in the
paper - this module resolves that gap with an explicit, documented
choice rather than silently assuming one.)

IMPLEMENTATION DECISIONS (none of the following are paper-specified):
    Base estimator: LogisticRegression, L2-regularized.
        This project's intrusion-classification task is binary, and
        L2-regularized logistic regression is a standard, fast, fully
        deterministic choice for an RFE base estimator (RFE requires
        many repeated model fits - one per elimination step - so a
        lightweight estimator is a practical, not paper-driven, choice).
    solver="liblinear"   - deterministic, supports binary classification.
    l1_ratio=0           - SCIKIT-LEARN 1.8+ API NOTE: the 'penalty'
                           parameter is DEPRECATED (removal in 1.10).
                           Per scikit-learn's current documentation,
                           l1_ratio=0 is the non-deprecated way to
                           express a pure L2 penalty (symmetric to how
                           LogisticL1Selector uses l1_ratio=1 for a
                           pure L1 penalty). This selector therefore
                           does NOT pass 'penalty' at all.
    C=1.0                - sklearn's own default; fixed and documented.
    max_iter=1000        - sklearn's own default; fixed and documented.
    random_state=42      - this project's standing convention.
    RFE step=1           - removes one feature per elimination round;
                           the slowest but most granular/deterministic
                           elimination schedule. Not paper-specified.
    RFE n_features_to_select=k - directly driven by this selector's
                           own `k` parameter, per the shared
                           BaseSelector contract.

RANKING / ORDERING:
RFE's own `support_` boolean mask identifies which k features were
selected; it does NOT provide a meaningful relative order among the
selected features beyond "selected" vs. "not selected" (the auxiliary
`ranking_` array only distinguishes eliminated features by *when* they
were removed, not the selected ones from each other - all selected
features share ranking_ value 1). This selector does not invent its
own secondary ranking for the selected subset: selected feature names
are returned in their ORIGINAL DataFrame column order, per explicit
project instruction. This is a reproducibility/determinism choice, not
a claim about relative importance among the k selected features.

SCALING:
This selector assumes X is already numerically preprocessed (this
project's pipeline uses MinMaxScaler upstream). No scaling is applied
here.

EDGE CASES:
A constant feature provides no useful separating information to the
wrapped LogisticRegression estimator and will generally be among the
first features RFE eliminates - no special-casing is implemented here;
this follows directly from RFE's own standard elimination behavior.
"""

import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

from src.feature_selection.base_selector import BaseSelector


class RFESelector(BaseSelector):
    """
    Feature selector using Recursive Feature Elimination (sklearn's
    RFE), wrapping an L2-regularized LogisticRegression estimator.

    Named in Das et al. 2022, Section IV-C, as one of the nine
    feature-selection methods. The base estimator, its hyperparameters,
    and RFE's step size are this project's own implementation
    decisions - see module docstring.
    """

    SOLVER = "liblinear"
    L1_RATIO = 0  # pure L2 penalty, expressed via the non-deprecated API
    C = 1.0
    MAX_ITER = 1000
    RANDOM_STATE = 42
    STEP = 1

    def __init__(self):
        super().__init__(method_name="RFE")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select k features via Recursive Feature Elimination.

        Returns the selected feature names in their ORIGINAL DataFrame
        column order (not an RFE-internal ranking) - see module
        docstring for why.
        """
        self._validate_inputs(X, y, k)

        estimator = LogisticRegression(
            solver=self.SOLVER,
            l1_ratio=self.L1_RATIO,
            C=self.C,
            max_iter=self.MAX_ITER,
            random_state=self.RANDOM_STATE,
        )

        rfe = RFE(
            estimator=estimator,
            n_features_to_select=k,
            step=self.STEP,
        )
        rfe.fit(X, y)

        column_names = list(X.columns)
        selected_features = [
            name for name, is_selected in zip(column_names, rfe.support_)
            if is_selected
        ]

        return selected_features