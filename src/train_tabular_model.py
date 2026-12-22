"""Train a tabular environmental association model from a lumpy-label CSV."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "model"
TARGET_COLUMN = "lumpy"
EXCLUDED_COLUMNS = ("region", "country", "reportingDate")
CATEGORICAL_COLUMNS = ("dominant_land_cover",)
SPATIAL_BLOCK_DEGREES = 0.25
TEST_SIZE = 0.2
RANDOM_STATE = 42


def prepare_data(frame, block_size=SPATIAL_BLOCK_DEGREES):
    """Validate labels, exclude target-leaking metadata, and group spatial blocks."""
    required = {TARGET_COLUMN, "x", "y", *EXCLUDED_COLUMNS, *CATEGORICAL_COLUMNS}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}.")
    if not math.isfinite(block_size) or block_size <= 0:
        raise ValueError("Spatial block size must be a positive finite number.")

    clean = frame.drop_duplicates().reset_index(drop=True)
    target = pd.to_numeric(clean[TARGET_COLUMN], errors="raise")
    if target.isna().any() or set(target.unique()) != {0, 1}:
        raise ValueError(f"'{TARGET_COLUMN}' must contain both binary labels 0 and 1.")

    excluded = {TARGET_COLUMN, *EXCLUDED_COLUMNS}
    feature_columns = [column for column in clean.columns if column not in excluded]
    features = clean[feature_columns].copy()
    categorical = [column for column in CATEGORICAL_COLUMNS if column in feature_columns]
    numeric = [column for column in feature_columns if column not in categorical]

    for column in numeric:
        features[column] = pd.to_numeric(features[column], errors="raise")
    if features.isna().any().any():
        missing = features.columns[features.isna().any()].tolist()
        raise ValueError(f"Predictor columns contain missing values: {', '.join(missing)}.")
    if not np.isfinite(features[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Numeric predictor columns contain non-finite values.")
    for column in categorical:
        features[column] = features[column].astype(str)

    groups = (
        np.floor(features["x"].to_numpy(dtype=float) / block_size).astype(np.int64).astype(str)
        + ":"
        + np.floor(features["y"].to_numpy(dtype=float) / block_size).astype(np.int64).astype(str)
    )
    return features, target.astype("int64"), groups, feature_columns, len(frame) - len(clean)


def build_pipeline(numeric_columns, categorical_columns):
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])


def train(csv_path, output_dir=DEFAULT_OUTPUT_DIR):
    """Train and evaluate on a geographically held-out 20% of unique grid blocks."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    frame = pd.read_csv(csv_path, low_memory=False)
    features, target, groups, feature_columns, duplicates_removed = prepare_data(frame)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_indices, test_indices = next(splitter.split(features, target, groups))
    train_target = target.iloc[train_indices]
    test_target = target.iloc[test_indices]
    if train_target.nunique() != 2 or test_target.nunique() != 2:
        raise ValueError("The geographic split must contain both labels in train and test.")

    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in feature_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    model = build_pipeline(numeric_columns, categorical_columns)
    model.fit(features.iloc[train_indices], train_target)

    probabilities = model.predict_proba(features.iloc[test_indices])[:, 1]
    predictions = (probabilities >= 0.5).astype("int64")
    report = classification_report(
        test_target,
        predictions,
        labels=[0, 1],
        target_names=["No lumpy label", "Lumpy label"],
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_row_count": int(len(test_indices)),
        "accuracy": float(accuracy_score(test_target, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(test_target, predictions)),
        "precision_lumpy": float(precision_score(test_target, predictions, zero_division=0)),
        "recall_lumpy": float(recall_score(test_target, predictions, zero_division=0)),
        "f1_lumpy": float(f1_score(test_target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_target, probabilities)),
        "average_precision": float(average_precision_score(test_target, probabilities)),
        "confusion_matrix": confusion_matrix(test_target, predictions, labels=[0, 1]).tolist(),
        "classification_report": report,
        "majority_class_baseline_accuracy": float(max(test_target.mean(), 1 - test_target.mean())),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "lumpy_risk_model.joblib"
    metrics_path = output_dir / "tabular_evaluation.json"
    metadata_path = output_dir / "tabular_metadata.json"
    joblib.dump(model, model_path)
    metadata = {
        "model_type": "tabular environmental/location association classifier",
        "target_column": TARGET_COLUMN,
        "class_labels": {"0": "No lumpy label", "1": "Lumpy label"},
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "decision_threshold": 0.5,
        "spatial_block_degrees": SPATIAL_BLOCK_DEGREES,
        "test_fraction": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "duplicates_removed": duplicates_removed,
        "train_row_count": int(len(train_indices)),
        "test_row_count": int(len(test_indices)),
        "train_class_counts": {
            str(label): int(count) for label, count in train_target.value_counts().sort_index().items()
        },
        "test_class_counts": {
            str(label): int(count) for label, count in test_target.value_counts().sort_index().items()
        },
        "disclaimer": (
            "This model estimates associations in the supplied tabular dataset. "
            "It does not diagnose an individual animal or analyze cattle photographs."
        ),
    }
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return model_path, metrics_path, metadata_path, metrics, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Path to the lumpy-label CSV.")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory for the model and evaluation files.",
    )
    args = parser.parse_args()
    model_path, metrics_path, metadata_path, metrics, metadata = train(
        args.csv, args.output_dir
    )
    print(f"Removed exact duplicate rows: {metadata['duplicates_removed']}")
    print(f"Saved model: {model_path}")
    print(f"Saved evaluation: {metrics_path}")
    print(f"Saved metadata: {metadata_path}")
    print(json.dumps({key: value for key, value in metrics.items() if key != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
