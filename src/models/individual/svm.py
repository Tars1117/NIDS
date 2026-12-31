"""Support Vector Machine (SVM) factory.

[PAPER]        Table III: C=1.0, kernel='rbf', degree=3, gamma='scale', coef0=0.0,
               shrinking=True, probability=True.
[INFERENCE]    SVC is the scikit-learn class; the paper does not name it.
[OUR DECISION] random_state=42 is set for reproducibility (probability=True uses an
               internal randomised procedure; the paper gives no seed).
"""
from sklearn.svm import SVC

PAPER_PARAMS: dict = {
    "C": 1.0,
    "kernel": "rbf",
    "degree": 3,
    "gamma": "scale",
    "coef0": 0.0,
    "shrinking": True,
    "probability": True,
}
OUR_DECISION_PARAMS: dict = {"random_state": 42}
NOT_APPLIED_PAPER_PARAMS: dict = {}


def build_svm(**overrides) -> SVC:
    params = {**PAPER_PARAMS, **OUR_DECISION_PARAMS, **overrides}
    return SVC(**params)
