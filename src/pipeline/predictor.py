"""Inference using the saved CICIDS2017 RF + Ens_DT experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "experiment_200k"
RESULTS_DIR = PROJECT_ROOT / "results" / "experiment_200k"

BASE_MODEL_ORDER = ["DT", "LR", "NB", "NN", "SVM"]
IGNORED_INPUT_COLUMNS = {"Label", "Label_binary", "Label_original"}


class CICIDS2017Predictor:
    """Predict benign/attack labels using the saved RF + Ens_DT pipeline."""

    def __init__(self) -> None:
        scaler_path = MODEL_DIR / "holdout__scaler.joblib"
        feature_path = RESULTS_DIR / "feature_sets.json"

        if not scaler_path.is_file():
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")
        if not feature_path.is_file():
            raise FileNotFoundError(f"Feature list not found: {feature_path}")

        self.scaler = joblib.load(scaler_path)

        with feature_path.open(encoding="utf-8") as file:
            feature_sets = json.load(file)

        self.all_features = list(self.scaler.feature_names_in_)
        self.selected_features = list(feature_sets["RF"])

        if len(self.all_features) != 78:
            raise ValueError(
                f"Expected 78 scaler features; found {len(self.all_features)}"
            )
        if len(self.selected_features) != 20:
            raise ValueError(
                f"Expected 20 RF features; found {len(self.selected_features)}"
            )

        self.base_models = {}
        for name in BASE_MODEL_ORDER:
            path = MODEL_DIR / f"holdout__RF__{name}.joblib"
            self.base_models[name] = joblib.load(path)

            if self.base_models[name].n_features_in_ != len(self.selected_features):
                raise ValueError(f"{name} model has an unexpected input feature count")

            model_features = list(
                getattr(self.base_models[name], "feature_names_in_", [])
            )
            if model_features and model_features != self.selected_features:
                raise ValueError(f"{name} model's feature order does not match RF list")

        self.meta_model = joblib.load(MODEL_DIR / "holdout__RF__Ens_DT.joblib")

        if self.meta_model.n_features_in_ != len(BASE_MODEL_ORDER):
            raise ValueError("Ens_DT does not expect five stage-1 predictions")

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return predictions for rows containing CICIDS2017-style flow features.

        Required input: all 78 numeric feature columns used during training.
        Label columns, if present, are ignored. Input rows are not silently dropped.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        if frame.empty:
            raise ValueError("Input contains no rows")

        data = frame.copy()
        data.columns = data.columns.astype(str).str.strip()

        if data.columns.duplicated().any():
            duplicates = data.columns[data.columns.duplicated()].tolist()
            raise ValueError(f"Duplicate columns after whitespace cleanup: {duplicates}")

        data = data.drop(
            columns=[c for c in IGNORED_INPUT_COLUMNS if c in data.columns],
            errors="ignore",
        )

        missing = [c for c in self.all_features if c not in data.columns]
        if missing:
            raise ValueError(
                f"Missing {len(missing)} required features: {missing}"
            )

        # Reorder columns to exactly match the scaler's training schema.
        X = data.loc[:, self.all_features].apply(pd.to_numeric, errors="raise")

        values = X.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                "Input contains NaN or infinity. Clean or correct these rows first."
            )

        scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=self.all_features,
            index=X.index,
        )
        selected = scaled.loc[:, self.selected_features]

        # Stage 1: hard labels, in the exact order used during training.
        stage1 = pd.DataFrame(
            {
                name: self.base_models[name].predict(selected).astype(int)
                for name in BASE_MODEL_ORDER
            },
            index=X.index,
        )

        # Stage 2: Ens_DT expects five binary predictions, not raw flow features.
        final_prediction = self.meta_model.predict(stage1).astype(int)

        result = pd.DataFrame(index=X.index)
        result["prediction_binary"] = final_prediction
        result["prediction"] = np.where(
            final_prediction == 1, "Attack", "Benign"
        )

        if hasattr(self.meta_model, "predict_proba"):
            probabilities = self.meta_model.predict_proba(stage1)
            class_positions = np.where(self.meta_model.classes_ == 1)[0]
            if len(class_positions):
                result["attack_probability"] = probabilities[:, class_positions[0]]

        for name in BASE_MODEL_ORDER:
            result[f"{name}_prediction"] = stage1[name]

        return result
