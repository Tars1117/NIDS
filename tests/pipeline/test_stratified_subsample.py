import numpy as np
import pandas as pd
import pytest

from src.pipeline.sampling import stratified_subsample, stratified_subsample_frame


def _xy(n=1000, pos=0.2):
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(n) < pos).astype(int))
    return pd.DataFrame({"a": rng.random(n), "b": rng.random(n)}), y


def test_exact_size_and_class_proportions_preserved():
    X, y = _xy()
    Xs, ys = stratified_subsample(X, y, 200, random_state=42)
    assert len(Xs) == len(ys) == 200
    assert ys.mean() == pytest.approx(y.mean(), abs=0.01)


def test_deterministic_with_fixed_seed():
    X, y = _xy()
    a, _ = stratified_subsample(X, y, 300, random_state=42)
    b, _ = stratified_subsample(X, y, 300, random_state=42)
    assert a.index.equals(b.index)


def test_none_or_large_n_returns_inputs_and_inputs_not_modified():
    X, y = _xy(100)
    snapshot = X.copy()
    assert stratified_subsample(X, y, None)[0] is X
    assert stratified_subsample(X, y, 1000)[0] is X
    stratified_subsample(X, y, 50)
    pd.testing.assert_frame_equal(X, snapshot)


def test_n_smaller_than_classes_rejected():
    X, y = _xy(100)
    with pytest.raises(ValueError):
        stratified_subsample(X, y, 1)


def test_frame_variant_keeps_label_column():
    X, y = _xy()
    df = X.assign(label=y)
    out = stratified_subsample_frame(df, "label", 250, 42)
    assert len(out) == 250 and "label" in out.columns
