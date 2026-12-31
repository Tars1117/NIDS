"""Logistic Regression (LR) factory.

[PAPER]        Table III (LR / Ens_LR): random_state=0, solver='lbfgs',
               multi_class='multinomial'.
[VERIFIED ENVIRONMENT] scikit-learn 1.9.0 rejects ``multi_class`` with
               TypeError (RI-2).
[OUR DECISION] ``multi_class`` is NOT passed. random_state=0 and solver='lbfgs'
               are applied as stated. max_iter is left at the library default
               (the paper does not state it); any ConvergenceWarning is not hidden.
[INFERENCE]    The CICIDS2017 task is binary, so the multinomial/one-vs-rest
               distinction is not expected to matter; not verified numerically.
"""
from sklearn.linear_model import LogisticRegression

PAPER_PARAMS: dict = {"random_state": 0, "solver": "lbfgs"}
OUR_DECISION_PARAMS: dict = {}
NOT_APPLIED_PAPER_PARAMS: dict = {"multi_class": "multinomial"}


def build_logistic_regression(**overrides) -> LogisticRegression:
    params = {**PAPER_PARAMS, **OUR_DECISION_PARAMS, **overrides}
    return LogisticRegression(**params)
