"""Naive Bayes (NB) factory.

[PAPER]     Table III: alpha=1.0, binarize=0.0, fit_prior=True, class_prior=None.
[INFERENCE] BernoulliNB is the scikit-learn class whose signature accepts all four
            parameters; the paper does not name the class.
[VERIFIED ENVIRONMENT] BernoulliNB in 1.9.0 also has force_alpha=True (library
            default, NOT a paper parameter); it is left at the library default.
[INFERENCE] On MinMax-scaled input binarize=0.0 reduces each feature to
            "above 0 or not".
"""
from sklearn.naive_bayes import BernoulliNB

PAPER_PARAMS: dict = {"alpha": 1.0, "binarize": 0.0, "fit_prior": True, "class_prior": None}
OUR_DECISION_PARAMS: dict = {}
NOT_APPLIED_PAPER_PARAMS: dict = {}


def build_naive_bayes(**overrides) -> BernoulliNB:
    params = {**PAPER_PARAMS, **OUR_DECISION_PARAMS, **overrides}
    return BernoulliNB(**params)
