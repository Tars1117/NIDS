import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.models.ensemble.ensemble_models import (
    ENSEMBLE_ORDER,
    NOT_APPLIED_PAPER_PARAMS,
    build_stage2_models,
)
from src.models.factories import INDIVIDUAL_ORDER, build_individual_models, parameter_report


def test_individual_models_order_and_types():
    models = build_individual_models()
    assert tuple(models) == ("DT", "LR", "NB", "NN", "SVM")
    assert isinstance(models["DT"], DecisionTreeClassifier)
    assert isinstance(models["LR"], LogisticRegression)
    assert isinstance(models["NB"], BernoulliNB)
    assert isinstance(models["NN"], MLPClassifier)
    assert isinstance(models["SVM"], SVC)


def test_table_iii_values_applied():
    m = build_individual_models()
    lr, nb, nn, svm = m["LR"].get_params(), m["NB"].get_params(), m["NN"].get_params(), m["SVM"].get_params()
    assert (lr["random_state"], lr["solver"]) == (0, "lbfgs")
    assert (nb["alpha"], nb["binarize"], nb["fit_prior"], nb["class_prior"]) == (1.0, 0.0, True, None)
    assert (nn["solver"], nn["alpha"], nn["hidden_layer_sizes"], nn["random_state"]) == ("lbfgs", 1e-5, (5, 2), 1)
    for k, v in dict(C=1.0, kernel="rbf", degree=3, gamma="scale", coef0=0.0, shrinking=True, probability=True).items():
        assert svm[k] == v


def test_lr_multi_class_not_passed_and_recorded():
    lr = build_individual_models()["LR"]
    assert "multi_class" not in lr.get_params()
    rows = [r for r in parameter_report() if r["parameter"] == "multi_class"]
    assert rows and rows[0]["applied"] is False and rows[0]["label"] == "[PAPER]"


def test_environment_rejects_multi_class_RI2():
    # [VERIFIED ENVIRONMENT] documents RI-2; informative if the sklearn version changes.
    with pytest.raises(TypeError):
        LogisticRegression(random_state=0, solver="lbfgs", multi_class="multinomial")


def test_environment_rejects_novelty_RI1():
    with pytest.raises(TypeError):
        MLPClassifier(novelty=True)


def test_ens_nn_novelty_not_passed_but_recorded():
    stage2 = build_stage2_models()
    assert "novelty" not in stage2["Ens_NN"].get_params()
    assert NOT_APPLIED_PAPER_PARAMS["Ens_NN"] == {"novelty": True}


def test_stage2_models_use_same_params_as_stage1():
    s1, s2 = build_individual_models(), build_stage2_models()
    for a, b in (("LR", "Ens_LR"), ("DT", "Ens_DT"), ("NB", "Ens_NB"), ("NN", "Ens_NN"), ("SVM", "Ens_SVM")):
        assert s1[a].get_params() == s2[b].get_params()
    assert tuple(s2) == ENSEMBLE_ORDER


def test_parameter_report_labels_seeds_as_our_decision():
    rows = parameter_report()
    seeds = [r for r in rows if r["model"] in ("DT", "SVM") and r["parameter"] == "random_state"]
    assert seeds and all(r["label"] == "[OUR DECISION]" for r in seeds)
    assert not any(r["parameter"] == "force_alpha" for r in rows)  # not a paper parameter
