import numpy as np
import pandas as pd
import pytest

from src.pipeline.predictor import CICIDS2017Predictor


@pytest.fixture(scope="module")
def predictor():
    """Load the saved inference artifacts once for this test module."""
    return CICIDS2017Predictor()


@pytest.fixture
def valid_frame(predictor):
    """Create small synthetic input with the exact required feature schema."""
    return pd.DataFrame(
        np.zeros((3, len(predictor.all_features))),
        columns=predictor.all_features,
    )


def test_predict_returns_expected_columns(predictor, valid_frame):
    result = predictor.predict(valid_frame)

    expected = {
        "prediction_binary",
        "prediction",
        "attack_probability",
        "DT_prediction",
        "LR_prediction",
        "NB_prediction",
        "NN_prediction",
        "SVM_prediction",
    }

    assert expected.issubset(result.columns)
    assert len(result) == len(valid_frame)


def test_predictions_have_valid_binary_labels(predictor, valid_frame):
    result = predictor.predict(valid_frame)

    assert set(result["prediction_binary"].unique()).issubset({0, 1})
    assert set(result["prediction"].unique()).issubset({"Benign", "Attack"})

    expected_labels = result["prediction_binary"].map(
        {0: "Benign", 1: "Attack"}
    )
    assert result["prediction"].equals(expected_labels)


def test_attack_probabilities_are_valid(predictor, valid_frame):
    result = predictor.predict(valid_frame)

    assert result["attack_probability"].between(0, 1).all()


def test_missing_feature_raises_error(predictor, valid_frame):
    incomplete = valid_frame.drop(columns=[predictor.all_features[0]])

    with pytest.raises(ValueError, match="Missing"):
        predictor.predict(incomplete)


def test_empty_input_raises_error(predictor):
    empty = pd.DataFrame(columns=predictor.all_features)

    with pytest.raises(ValueError, match="no rows"):
        predictor.predict(empty)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_values_raise_error(predictor, valid_frame, bad_value):
    invalid = valid_frame.copy()
    invalid.loc[0, predictor.all_features[0]] = bad_value

    with pytest.raises(ValueError, match="NaN or infinity"):
        predictor.predict(invalid)


def test_non_numeric_feature_raises_error(predictor, valid_frame):
    invalid = valid_frame.copy()
    feature = predictor.all_features[0]

    # Convert the column to object dtype so pandas accepts the invalid string.
    invalid[feature] = invalid[feature].astype(object)
    invalid.loc[0, feature] = "not-a-number"

    with pytest.raises((ValueError, TypeError)):
        predictor.predict(invalid)


def test_whitespace_in_column_names_is_normalized(predictor, valid_frame):
    spaced = valid_frame.copy()
    spaced.columns = [" " + name + " " for name in spaced.columns]

    result = predictor.predict(spaced)

    assert len(result) == len(valid_frame)


def test_duplicate_columns_after_cleanup_raise_error(predictor, valid_frame):
    first_feature = predictor.all_features[0]
    duplicate = pd.concat(
        [valid_frame, valid_frame[[first_feature]]],
        axis=1,
    )
    duplicate.columns = list(valid_frame.columns) + [
        " " + first_feature + " "
    ]

    with pytest.raises(ValueError, match="Duplicate columns"):
        predictor.predict(duplicate)
