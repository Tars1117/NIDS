import sys
from types import SimpleNamespace

import pandas as pd

from src.pipeline import adapters
from src.pipeline import run_cicids2017 as cli


class FakeCleaner:
    """
    Small fake cleaner used only for testing the optional
    CICIDS2017 balancing behavior.
    """

    def __init__(self, *args, **kwargs):
        self.run_all_called = False
        self.balance_called = False
        self.balance_label = None
        self.call_order = []

        self.df = pd.DataFrame(
            {
                "Label_original": (
                    ["BENIGN"] * 900
                    + ["DoS"] * 100
                ),
                "Label_binary": (
                    [0] * 900
                    + [1] * 100
                ),
                "feature_1": list(range(1000)),
            }
        )

    def run_all(self):
        self.run_all_called = True
        self.call_order.append("run_all")
        return self.df.copy()

    def balance(self, df, label_column):
        self.balance_called = True
        self.balance_label = label_column
        self.call_order.append("balance")

        counts = df[label_column].value_counts()
        minority_count = counts.min()

        pieces = []

        for class_value in counts.index:
            class_df = df[df[label_column] == class_value]

            pieces.append(
                class_df.sample(
                    n=minority_count,
                    random_state=42,
                )
            )

        balanced = pd.concat(
            pieces,
            ignore_index=True,
        )

        return balanced.sample(
            frac=1,
            random_state=42,
        ).reset_index(drop=True)


def test_load_default_does_not_balance(monkeypatch):
    fake = FakeCleaner()

    monkeypatch.setattr(
        adapters,
        "CICIDS2017Cleaner",
        lambda *args, **kwargs: fake,
    )

    df, label_col = adapters.load_cicids2017_frame()

    assert label_col == "Label_binary"
    assert len(df) == 1000

    assert fake.run_all_called is True
    assert fake.balance_called is False

    counts = df["Label_binary"].value_counts().to_dict()

    assert counts == {
        0: 900,
        1: 100,
    }


def test_load_balance_uses_label_binary(monkeypatch):
    fake = FakeCleaner()

    monkeypatch.setattr(
        adapters,
        "CICIDS2017Cleaner",
        lambda *args, **kwargs: fake,
    )

    df, label_col = adapters.load_cicids2017_frame(
        balance=True
    )

    assert label_col == "Label_binary"

    counts = df["Label_binary"].value_counts()

    assert counts[0] == 100
    assert counts[1] == 100

    assert fake.run_all_called is True
    assert fake.balance_called is True

    assert fake.balance_label == "Label_binary"

    assert fake.call_order == [
        "run_all",
        "balance",
    ]


def test_balance_is_applied_before_returning_frame(monkeypatch):
    fake = FakeCleaner()

    monkeypatch.setattr(
        adapters,
        "CICIDS2017Cleaner",
        lambda *args, **kwargs: fake,
    )

    df, label_col = adapters.load_cicids2017_frame(
        balance=True
    )

    # The adapter must return the balanced frame.
    assert len(df) == 200

    # The balance must happen before the frame reaches
    # the experiment pipeline.
    assert fake.call_order == [
        "run_all",
        "balance",
    ]

    # Both benign and attack classes must be equally represented.
    counts = df[label_col].value_counts()

    assert counts[0] == counts[1] == 100


def test_cli_balance_flag(monkeypatch):
    captured = {
        "balance": None,
    }

    fake_df = pd.DataFrame(
        {
            "Label_binary": [0, 0, 1, 1],
            "feature_1": [1, 2, 3, 4],
        }
    )

    def fake_loader(balance=False):
        captured["balance"] = balance

        return fake_df, "Label_binary"

    def fake_run_experiment(*args, **kwargs):
        return SimpleNamespace(
            best_overall=pd.DataFrame(
                {
                    "feature_set": ["FULL"],
                    "model": ["DT"],
                    "f1": [0.99],
                    "fpr": [0.01],
                    "train_time_s": [0.1],
                }
            ),
            saved={
                "written": [],
            },
        )

    monkeypatch.setattr(
        cli,
        "load_cicids2017_frame",
        fake_loader,
    )

    monkeypatch.setattr(
        cli,
        "get_feature_selectors",
        lambda: ({}, None),
    )

    monkeypatch.setattr(
        cli,
        "run_experiment",
        fake_run_experiment,
    )

    # Without --balance
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_cicids2017.py",
            "--mode",
            "holdout",
        ],
    )

    cli.main()

    assert captured["balance"] is False

    # With --balance
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_cicids2017.py",
            "--mode",
            "holdout",
            "--balance",
        ],
    )

    cli.main()

    assert captured["balance"] is True