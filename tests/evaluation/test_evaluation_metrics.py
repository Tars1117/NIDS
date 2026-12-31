import numpy as np
import pytest

from src.evaluation.metrics import compute_metrics, confusion_counts, safe_div


def _from_counts(tp, fp, tn, fn):
    y_true = np.array([1] * (tp + fn) + [0] * (fp + tn))
    y_pred = np.array([1] * tp + [0] * fn + [1] * fp + [0] * tn)
    return y_true, y_pred


def test_table_viii_nsl_kdd_reproduced_with_standard_f1():
    # Paper Table VIII (NSL-KDD): TP=640, FP=9, TN=191, FN=160 -> F1 0.883 (harmonic mean form)
    m = compute_metrics(*_from_counts(640, 9, 191, 160))
    assert m["f1"] == pytest.approx(1280 / 1449)
    assert round(m["f1"], 3) == 0.883
    assert round(m["accuracy"], 3) == 0.831
    assert round(m["precision"], 3) == 0.986
    assert round(m["recall"], 3) == 0.8
    assert m["fpr"] == pytest.approx(9 / 200)


def test_printed_paper_f1_formula_is_not_used():
    tp, fp, tn, fn = 640, 9, 191, 160
    printed = 2 * tp / (2 * tn + fp + fn)  # paper's printed form, > 1 here
    assert printed > 1
    assert compute_metrics(*_from_counts(tp, fp, tn, fn))["f1"] <= 1


def test_f1_is_harmonic_mean_of_precision_and_recall():
    m = compute_metrics(*_from_counts(30, 10, 50, 20))
    p, r = m["precision"], m["recall"]
    assert m["f1"] == pytest.approx(2 * p * r / (p + r))


def test_fpr_definition_and_zero_division():
    y_true, y_pred = _from_counts(0, 0, 10, 0)  # no positives at all, none predicted
    m = compute_metrics(y_true, y_pred)
    assert (m["precision"], m["recall"], m["f1"], m["fpr"]) == (0.0, 0.0, 0.0, 0.0)
    assert safe_div(1, 0, zero_division=0.0) == 0.0
    y_true2, y_pred2 = _from_counts(5, 0, 0, 0)  # no negatives -> FPR denominator is zero
    assert compute_metrics(y_true2, y_pred2)["fpr"] == 0.0


def test_confusion_counts_when_class_missing():
    assert confusion_counts([1, 1], [1, 1]) == {"tn": 0, "fp": 0, "fn": 0, "tp": 2}


def test_auc_uses_scores_or_hard_labels_and_records_source():
    y = np.array([0, 0, 1, 1])
    with_scores = compute_metrics(y, [0, 1, 1, 1], y_score=[0.1, 0.4, 0.35, 0.8])
    assert with_scores["auc_source"] == "scores"
    assert with_scores["roc_auc"] == pytest.approx(0.75)
    hard = compute_metrics(y, [0, 0, 1, 1])
    assert hard["auc_source"] == "hard_labels" and hard["roc_auc"] == 1.0


def test_auc_undefined_for_single_class():
    m = compute_metrics([1, 1, 1], [1, 0, 1], y_score=[0.9, 0.2, 0.8])
    assert np.isnan(m["roc_auc"]) and m["auc_source"] == "undefined_single_class"
