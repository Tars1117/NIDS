
"""FastAPI backend for CICIDS2017 intrusion prediction."""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.predictor import CICIDS2017Predictor

import json
from pathlib import Path

predictor: CICIDS2017Predictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load saved ML artifacts once when the API starts."""
    global predictor
    predictor = CICIDS2017Predictor()
    yield
    predictor = None


app = FastAPI(
    title="Network Intrusion Detection API",
    description=(
        "Predicts Benign or Attack labels using the saved "
        "CICIDS2017 RF + Ens_DT inference pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class FlowRecord(BaseModel):
    """One network-flow record containing the expected feature columns."""

    model_config = ConfigDict(extra="allow")

    features: dict[str, float]


class PredictionRequest(BaseModel):
    """A batch of network-flow records."""

    records: list[FlowRecord] = Field(min_length=1, max_length=1000)


@app.get("/")
def root():
    return {
        "message": "Network Intrusion Detection API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if predictor is not None else "not_ready",
        "model_loaded": predictor is not None,
    }


@app.get("/schema")
def schema():
    """Return the exact feature schema expected by the loaded model."""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded.",
        )

    return {
        "feature_count": len(predictor.all_features),
        "features": predictor.all_features,
        "ignored_columns": [
            "Label",
            "Label_binary",
            "Label_original",
        ],
        "max_records_per_request": 1000,
    }

@app.get("/experiments/model-comparison")
def model_comparison():
    """Return saved model metrics from the 200K validation experiment."""
    project_root = Path(__file__).resolve().parents[2]
    results_dir = project_root / "results" / "experiment_200k"

    metrics_path = results_dir / "metrics_holdout.csv"
    best_model_path = results_dir / "best_model_holdout.json"

    if not metrics_path.exists() or not best_model_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Saved experiment metrics were not found.",
        )

    metrics_df = pd.read_csv(metrics_path)
    metrics_df = metrics_df.astype(object).where(
        pd.notna(metrics_df), None
    )

    with best_model_path.open("r", encoding="utf-8") as file:
        best_model = json.load(file)

    return {
        "experiment": "experiment_200k",
        "evaluation": "Validation set (val30)",
        "metrics": metrics_df.to_dict(orient="records"),
        "best_model": best_model["overall"],
        "selection_rule": best_model["selection_rule"],
    }


@app.get("/experiments/feature-selection")
def feature_selection_results():
    """Return saved feature sets and their feature counts."""
    project_root = Path(__file__).resolve().parents[2]
    results_dir = project_root / "results" / "experiment_200k"

    feature_sets_path = results_dir / "feature_sets.json"
    best_model_path = results_dir / "best_model_holdout.json"

    if not feature_sets_path.exists() or not best_model_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Saved feature-selection results were not found.",
        )

    with feature_sets_path.open("r", encoding="utf-8") as file:
        feature_sets = json.load(file)

    with best_model_path.open("r", encoding="utf-8") as file:
        best_model = json.load(file)

    return {
        "experiment": "experiment_200k",
        "feature_sets": {
            name: {
                "count": len(features),
                "features": features,
            }
            for name, features in feature_sets.items()
        },
        "best_model": best_model["overall"],
        "per_feature_set": best_model["per_feature_set"],
        "enfs_rule": (
            "A feature is selected when it receives at least "
            "5 votes from the 8 implemented selectors."
        ),
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    """Classify supplied network-flow records."""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded.",
        )

    try:
        frame = pd.DataFrame(
            [record.features for record in request.records]
        )
        predictions = predictor.predict(frame)

        results = predictions.astype(object).where(
            pd.notna(predictions), None
        ).to_dict(orient="records")

        # Convert NumPy scalar values to ordinary JSON-compatible values.
        cleaned_results = [
            {
                key: value.item() if hasattr(value, "item") else value
                for key, value in row.items()
            }
            for row in results
        ]

        return {
            "count": len(cleaned_results),
            "predictions": cleaned_results,
        }

    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error.",
        ) from exc
