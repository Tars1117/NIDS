"""Neural Network (NN) factory.

[PAPER]     Table III (NN): solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(5, 2),
            random_state=1.
[INFERENCE] MLPClassifier is the scikit-learn class; the paper does not name it.
[PAPER]     Table III also lists novelty=True for Ens_NN only.
[VERIFIED ENVIRONMENT] MLPClassifier in 1.9.0 rejects ``novelty`` (TypeError) (RI-1).
[OUR DECISION] ``novelty`` is NOT passed; no other estimator is substituted.
            max_iter is left at the library default; warnings are not hidden.
"""
from sklearn.neural_network import MLPClassifier

PAPER_PARAMS: dict = {
    "solver": "lbfgs",
    "alpha": 1e-5,
    "hidden_layer_sizes": (5, 2),
    "random_state": 1,
}
OUR_DECISION_PARAMS: dict = {}
NOT_APPLIED_PAPER_PARAMS: dict = {}  # novelty=True applies to Ens_NN only; see ensemble_models


def build_neural_network(**overrides) -> MLPClassifier:
    params = {**PAPER_PARAMS, **OUR_DECISION_PARAMS, **overrides}
    return MLPClassifier(**params)
