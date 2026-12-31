import pandas as pd
import pytest

from src.evaluation.selection import rank_models, select_best


def _df(rows):
    return pd.DataFrame(rows, columns=["model", "f1", "fpr", "train_time_s"])


def test_highest_f1_wins():
    assert select_best(_df([("A", 0.90, 0.10, 1), ("B", 0.95, 0.30, 99), ("C", 0.80, 0.0, 0.1)]))["model"] == "B"


def test_tie_on_f1_lower_fpr_wins():
    assert select_best(_df([("A", 0.9, 0.05, 1), ("B", 0.9, 0.02, 50)]))["model"] == "B"


def test_tie_on_f1_and_fpr_lower_time_wins():
    assert select_best(_df([("A", 0.9, 0.05, 10), ("B", 0.9, 0.05, 2)]))["model"] == "B"


def test_full_tie_is_deterministic_by_name():
    assert select_best(_df([("Z", 0.9, 0.05, 1), ("A", 0.9, 0.05, 1)]))["model"] == "A"


def test_rounding_makes_near_ties_fall_through_to_fpr():
    df = _df([("A", 0.9951, 0.010, 1), ("B", 0.9949, 0.005, 1)])
    assert select_best(df)["model"] == "A"
    assert select_best(df, round_decimals=3)["model"] == "B"


def test_rank_order_and_empty_input():
    ranked = rank_models(_df([("A", 0.5, 0.1, 1), ("B", 0.7, 0.1, 1), ("C", 0.6, 0.1, 1)]))
    assert ranked["model"].tolist() == ["B", "C", "A"]
    with pytest.raises(ValueError):
        select_best(_df([]))
