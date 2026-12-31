"""
logistic_l1.py

Logistic Regression with L1 regularization - feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "Logistic Regression
with L1 Penalty" as one of the nine feature-selection methods in their
EnFS approach. The paper does NOT specify hyperparameters for this
feature-selection use of logistic regression - those are this project's
own implementation decisions, documented below.

IMPORTANT DISTINCTION FROM A DIFFERENT, SEPARATE COMPONENT:
Table III of the paper DOES specify hyperparameters for a plain
Logistic Regression (LR) - but that LR is one of the paper's five
INDIVIDUAL CLASSIFIERS (random_state=0, solver='lbfgs',
multi_class='multinomial', NO L1 penalty) used later in the SupEnML
classification stage - a different component, not yet implemented in
this project. This selector is NOT that classifier, and Table III's
hyperparameters do not apply here.

This selector is part of this project's explicit 8-method reproducible
EnFS variant (the paper's ninth method, SFPR, was found to be
unreproducible from available sources; this method is not a substitute
for SFPR).

SCOPE DECISION: BINARY CLASSIFICATION ONLY (implementation decision):
This project's actual intrusion-detection task is binary
(BENIGN=0, attack=1). This selector explicitly supports binary targets
ONLY and raises a clear ValueError for any target with more than 2
classes, for two independent reasons:
  1. It matches this project's actual, sole use case - no multiclass
     labels exist anywhere in this pipeline.
  2. The chosen solver ('liblinear', see below) does not support
     multiclass classification at all in the installed scikit-learn
     version (confirmed: "The 'liblinear' solver does not support
     multiclass classification (n_classes >= 3)").
Adding genuine multiclass support (e.g. via OneVsRestClassifier) was
considered and explicitly rejected as unnecessary complexity for a
selector that will only ever see binary labels in this project.

FIXED CONFIGURATION (implementation decisions for this project, NOT
paper-specified):
    solver="liblinear"  - supports a pure L1 penalty via l1_ratio=1 (see
                           below) for binary targets, and is fully
                           deterministic.
    l1_ratio=1           - IMPORTANT API NOTE: as of scikit-learn 1.8,
                           the 'penalty' parameter is DEPRECATED (slated
                           for removal in 1.10) in favor of 'l1_ratio'.
                           Per scikit-learn's own current documentation:
                           "Use l1_ratio=1 instead of penalty='l1'."
                           This selector therefore does NOT pass
                           'penalty' at all (leaving it at its default,
                           as scikit-learn now recommends) and instead
                           sets l1_ratio=1 to obtain a pure L1 penalty -
                           this is a compatibility-driven implementation
                           decision, matching the originally-intended
                           L1 regularization exactly, just expressed
                           through the current non-deprecated API
                           rather than the old 'penalty="l1"' spelling.
    C=1.0                - inverse regularization strength; sklearn's
                           own default value, fixed and documented
                           explicitly here rather than left as an
                           unexamined default.
    max_iter=1000        - sklearn's own default; documented explicitly.
    random_state=42      - this project's standing convention; set here
                           for defensiveness even though 'liblinear' is
                           deterministic for this configuration.

FEATURE IMPORTANCE:
For binary classification, sklearn's LogisticRegression with
l1_ratio=1 produces model.coef_ with shape (1, n_features); importance
is abs(coef_[0]). No multi-class aggregation logic is needed or present,
since multiclass targets are rejected before fitting (see above).

EDGE CASE HANDLING: a coefficient driven to exactly 0.0 by the L1
penalty naturally ranks lowest; if ALL coefficients are exactly zero,
the deterministic tie-break (original column order) governs the order.
Ties are broken deterministically using original column order. This
selector does not modify X or y, and assumes X is already numeric and
preprocessed (e.g. MinMax-scaled) upstream - no scaling is applied here.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.feature_selection.base_selector import BaseSelector


class LogisticL1Selector(BaseSelector):
    """
    Feature selector using Logistic Regression with a pure L1 penalty
    (expressed via l1_ratio=1, per current scikit-learn API - see
    module docstring) and coefficient magnitude as feature importance.

    Named in Das et al. 2022, Section IV-C, as "Logistic Regression with
    L1 Penalty" - one of the nine feature-selection methods.

    BINARY CLASSIFICATION ONLY - see module docstring for rationale.
    Raises ValueError for targets with more than 2 classes.
    """

    SOLVER = "liblinear"
    L1_RATIO = 1
    C = 1.0
    MAX_ITER = 1000
    RANDOM_STATE = 42

    def __init__(self):
        super().__init__(method_name="Logistic Regression L1")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features by descending absolute Logistic
        Regression (pure L1 penalty) coefficient magnitude.

        Raises
        ------
        ValueError
            If y contains more than 2 distinct classes. This selector
            is explicitly scoped to this project's binary intrusion-
            classification task - see module docstring.

        See module docstring for the fixed configuration, zero-
        coefficient handling, and tie-breaking rules.
        """
        self._validate_inputs(X, y, k)

        n_classes = y.nunique()
        if n_classes > 2:
            raise ValueError(
                f"LogisticL1Selector supports binary classification only "
                f"(this project's intrusion-detection task is binary: "
                f"BENIGN=0, attack=1). Got y with {n_classes} distinct "
                f"classes. Multiclass support was deliberately not "
                f"implemented - see module docstring."
            )

        model = LogisticRegression(
            solver=self.SOLVER,
            l1_ratio=self.L1_RATIO,
            C=self.C,
            max_iter=self.MAX_ITER,
            random_state=self.RANDOM_STATE,
        )
        model.fit(X, y)

        # Binary classification -> coef_ has shape (1, n_features).
        importances = np.abs(model.coef_[0])

        column_names = list(X.columns)

        ranked_indices = sorted(
            range(len(column_names)),
            key=lambda i: (-importances[i], i),
        )

        top_k_indices = ranked_indices[:k]
        selected_features = [column_names[i] for i in top_k_indices]

        return selected_features