"""Evaluate a saved classifier on the untouched test split."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.predict import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH
from src.preprocessing import CLASS_NAMES, build_image_dataset, list_images

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluate_model(model_path=DEFAULT_MODEL_PATH, metadata_path=DEFAULT_METADATA_PATH, dataset_path=None):
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    class_names = metadata.get("class_names")
    if not isinstance(class_names, list) or set(class_names) != set(CLASS_NAMES):
        raise ValueError(f"Expected model class labels: {', '.join(CLASS_NAMES)}.")
    test_directory = Path(dataset_path) if dataset_path else PROJECT_ROOT / "dataset" / "test"
    if not test_directory.is_dir():
        raise FileNotFoundError(f"Test dataset folder not found: {test_directory}")
    for class_name in class_names:
        if not list_images(test_directory / class_name):
            raise ValueError(f"No test images found in {test_directory / class_name}")
    test_data = build_image_dataset(
        test_directory, int(metadata.get("batch_size", 32)),
        metadata.get("preprocessing", "rescale_0_1"), shuffle=False,
    )
    model = tf.keras.models.load_model(model_path)
    truths = np.concatenate([labels.numpy() for _, labels in test_data])
    probabilities = model.predict(test_data, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    if len(truths) == 0:
        raise ValueError("The test split contains no readable images.")
    report = classification_report(
        truths, predictions, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    result = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_image_count": int(len(truths)),
        "class_names": class_names,
        "accuracy": float(accuracy_score(truths, predictions)),
        "precision_macro": float(precision_score(truths, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(truths, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(truths, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(truths, predictions, labels=list(range(len(class_names)))).tolist(),
        "classification_report": report,
    }
    output_directory = metadata_path.parent
    with (output_directory / "evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    save_confusion_matrix(result["confusion_matrix"], class_names, output_directory / "confusion_matrix.png")
    return result


def save_confusion_matrix(matrix, class_names, output_path):
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Greens")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
        xticklabels=class_names, yticklabels=class_names,
        ylabel="Actual", xlabel="Predicted", title="Test-set confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=18, ha="right", rotation_mode="anchor")
    threshold = max(map(max, matrix)) / 2 if matrix else 0
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            axis.text(
                column, row, matrix[row][column], ha="center", va="center",
                color="white" if matrix[row][column] > threshold else "#14532d",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained model on dataset/test.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--test-dir", type=Path, default=PROJECT_ROOT / "dataset" / "test")
    args = parser.parse_args()
    metrics = evaluate_model(args.model, args.metadata, args.test_dir)
    print(json.dumps({key: value for key, value in metrics.items() if key != "classification_report"}, indent=2))
    print(f"\nSaved evaluation.json and confusion_matrix.png beside {args.metadata}.")


if __name__ == "__main__":
    main()
