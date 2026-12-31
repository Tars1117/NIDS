"""Central registry of the paper's individual (stage-1) classifiers."""
from __future__ import annotations

from src.models.individual import (
    decision_tree,
    logistic_regression,
    naive_bayes,
    neural_network,
    svm,
)

# Column order of the stage-1 prediction matrix: DT | LR | NB | NN | SVM
INDIVIDUAL_ORDER = ("DT", "LR", "NB", "NN", "SVM")

_BUILDERS = {
    "DT": decision_tree.build_decision_tree,
    "LR": logistic_regression.build_logistic_regression,
    "NB": naive_bayes.build_naive_bayes,
    "NN": neural_network.build_neural_network,
    "SVM": svm.build_svm,
}
_MODULES = {
    "DT": decision_tree,
    "LR": logistic_regression,
    "NB": naive_bayes,
    "NN": neural_network,
    "SVM": svm,
}


def build_individual_models() -> dict:
    """Return fresh, unfitted stage-1 estimators in prediction-matrix column order."""
    return {name: _BUILDERS[name]() for name in INDIVIDUAL_ORDER}


def parameter_report() -> list[dict]:
    """Per-parameter provenance: [PAPER], [OUR DECISION], or paper value NOT applied."""
    rows: list[dict] = []
    for name in INDIVIDUAL_ORDER:
        mod = _MODULES[name]
        for p, v in mod.PAPER_PARAMS.items():
            rows.append({"model": name, "parameter": p, "value": v, "label": "[PAPER]", "applied": True})
        for p, v in mod.OUR_DECISION_PARAMS.items():
            rows.append({"model": name, "parameter": p, "value": v, "label": "[OUR DECISION]", "applied": True})
        for p, v in mod.NOT_APPLIED_PAPER_PARAMS.items():
            rows.append({"model": name, "parameter": p, "value": v, "label": "[PAPER]", "applied": False})
    return rows
