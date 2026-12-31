"""Stage-2 ensemble classifiers: Ens_LR, Ens_DT, Ens_NB, Ens_NN, Ens_SVM, Ens_MV.

[PAPER] Table III gives each ensemble classifier the same hyperparameters as its stage-1
        counterpart, except Ens_NN which additionally lists novelty=True.
[OUR DECISION] novelty=True is NOT passed (MLPClassifier rejects it; RI-1). The paper
        value is recorded in NOT_APPLIED_PAPER_PARAMS, not silently dropped.
"""
from __future__ import annotations

from src.models.ensemble.majority_voting import MajorityVoteClassifier
from src.models.individual.decision_tree import build_decision_tree
from src.models.individual.logistic_regression import build_logistic_regression
from src.models.individual.naive_bayes import build_naive_bayes
from src.models.individual.neural_network import build_neural_network
from src.models.individual.svm import build_svm

ENSEMBLE_ORDER = ("Ens_LR", "Ens_DT", "Ens_NB", "Ens_NN", "Ens_SVM", "Ens_MV")

NOT_APPLIED_PAPER_PARAMS = {
    "Ens_NN": {"novelty": True},
}
NOT_APPLIED_REASON = (
    "Paper-stated parameter, unsupported by MLPClassifier in scikit-learn 1.9.0; not applied."
)


def build_stage2_models() -> dict:
    """Return fresh, unfitted stage-2 estimators."""
    return {
        "Ens_LR": build_logistic_regression(),
        "Ens_DT": build_decision_tree(),
        "Ens_NB": build_naive_bayes(),
        "Ens_NN": build_neural_network(),
        "Ens_SVM": build_svm(),
        "Ens_MV": MajorityVoteClassifier(),
    }
