"""Decision Tree (DT) factory.

[PAPER]        Table III: DT / Ens_DT use "default parameters".
[OUR DECISION] random_state=42 is set for reproducibility (the paper gives no seed).
                It does not change any other default.
"""
from sklearn.tree import DecisionTreeClassifier

PAPER_PARAMS: dict = {}  # "default parameters"
OUR_DECISION_PARAMS: dict = {"random_state": 42}
NOT_APPLIED_PAPER_PARAMS: dict = {}


def build_decision_tree(**overrides) -> DecisionTreeClassifier:
    params = {**PAPER_PARAMS, **OUR_DECISION_PARAMS, **overrides}
    return DecisionTreeClassifier(**params)
