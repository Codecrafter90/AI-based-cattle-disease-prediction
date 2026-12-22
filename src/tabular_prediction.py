"""Load and score rows with the separately trained tabular model."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABULAR_MODEL_PATH = PROJECT_ROOT / "model" / "lumpy_risk_model.joblib"
DEFAULT_TABULAR_METADATA_PATH = PROJECT_ROOT / "model" / "tabular_metadata.json"


def load_tabular_model_bundle(
    model_path=DEFAULT_TABULAR_MODEL_PATH,
    metadata_path=DEFAULT_TABULAR_METADATA_PATH,
):
    """Load a locally trained tabular model and its feature metadata."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Tabular model not found: {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Tabular model metadata not found: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    feature_columns = metadata.get("feature_columns")
    categorical_columns = metadata.get("categorical_columns")
    if (
        not isinstance(feature_columns, list)
        or not feature_columns
        or not isinstance(categorical_columns, list)
        or any(column not in feature_columns for column in categorical_columns)
    ):
        raise ValueError("Tabular model metadata has an invalid feature schema.")
    return joblib.load(model_path), metadata


def prepare_prediction_features(frame, metadata):
    """Select and validate model features, ignoring any extra CSV columns."""
    feature_columns = metadata["feature_columns"]
    categorical_columns = metadata["categorical_columns"]
    missing_columns = [column for column in feature_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            "CSV is missing required model columns: " + ", ".join(missing_columns) + "."
        )
    features = frame[feature_columns].copy()
    if features.empty:
        raise ValueError("CSV contains no rows to score.")
    if features.isna().any().any():
        missing = features.columns[features.isna().any()].tolist()
        raise ValueError("Model input columns contain missing values: " + ", ".join(missing) + ".")

    numeric_columns = [
        column for column in feature_columns if column not in categorical_columns
    ]
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="raise")
    if not np.isfinite(features[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Numeric model input columns contain non-finite values.")
    for column in categorical_columns:
        features[column] = features[column].astype(str)
    return features


def score_tabular_frame(frame, model, metadata):
    """Add the model score and 0.5-threshold label to a copy of the input rows."""
    features = prepare_prediction_features(frame, metadata)
    probabilities = model.predict_proba(features)
    if (
        probabilities.ndim != 2
        or probabilities.shape != (len(features), 2)
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("The tabular model returned invalid prediction scores.")
    threshold = float(metadata.get("decision_threshold", 0.5))
    if not 0 <= threshold <= 1:
        raise ValueError("The tabular model has an invalid decision threshold.")
    result = frame.copy()
    result["model_lumpy_score"] = probabilities[:, 1]
    result["model_predicted_lumpy_label"] = np.where(
        probabilities[:, 1] >= threshold,
        "Lumpy label",
        "No lumpy label",
    )
    return result
