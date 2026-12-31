"""Build the named feature sets (FULL, individual FS methods, EnFS) from TRAINING data only.

The project's selector objects and EnsembleFeatureSelector are invoked through
    selector.select(X_train, y_train, k) -> list of selected column names
(a plain callable fn(X_train, y_train, k) is still accepted as a fallback).
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import pandas as pd

Selector = Callable[[pd.DataFrame, pd.Series, int], Sequence[str]]


def _select(
    name: str,
    selector,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k: int,
):
    """Call selector.select(X_train, y_train, k); fall back to a plain callable."""
    select = getattr(selector, "select", None)

    if callable(select):
        return select(X_train, y_train, k)

    if callable(selector):
        return selector(X_train, y_train, k)

    raise TypeError(
        f"Selector {name!r} must expose select(X, y, k) or be callable"
    )


def _validate(
    name: str,
    cols: Sequence[str],
    X_train: pd.DataFrame,
) -> list[str]:
    cols = list(cols)

    if not cols:
        raise ValueError(f"Feature set {name!r} is empty")

    if len(set(cols)) != len(cols):
        raise ValueError(f"Feature set {name!r} has duplicate features")

    missing = [c for c in cols if c not in X_train.columns]

    if missing:
        raise ValueError(
            f"Feature set {name!r} has unknown features: {missing[:5]}"
        )

    return cols


def build_feature_sets(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    selectors: Mapping[str, Selector],
    enfs: Selector | None,
    k: int,
    include_full: bool = True,
) -> dict[str, list[str]]:
    """Only training data is passed to the selectors (no test data, no labels from test)."""
    sets: dict[str, list[str]] = {}

    if include_full:
        sets["FULL"] = list(X_train.columns)

    for name, fn in selectors.items():
        sets[name] = _validate(
            name,
            _select(name, fn, X_train, y_train, k),
            X_train,
        )

    if enfs is not None:
        sets["EnFS"] = _validate(
            "EnFS",
            _select("EnFS", enfs, X_train, y_train, k),
            X_train,
        )

    return sets