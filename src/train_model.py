"""Train a two-class cattle image classifier and evaluate on held-out test data."""

import argparse
import hashlib
import json
from pathlib import Path

import tensorflow as tf

from src.evaluation import evaluate_model
from src.preprocessing import (
    CLASS_NAMES,
    IMAGE_SIZE,
    build_image_dataset,
    list_images,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "dataset"
MODEL_PATH = PROJECT_ROOT / "model" / "cattle_model.keras"
METADATA_PATH = PROJECT_ROOT / "model" / "metadata.json"


def validate_dataset(dataset_root):
    """Require all three disjoint, labelled splits with supported real images."""
    counts = {}
    seen_hashes = {}
    for split in ("train", "validation", "test"):
        split_path = dataset_root / split
        if not split_path.is_dir():
            raise FileNotFoundError(f"Required dataset split is missing: {split_path}")
        counts[split] = {}
        for class_name in CLASS_NAMES:
            class_path = split_path / class_name
            images = list_images(class_path)
            if not images:
                raise ValueError(
                    f"No JPG/JPEG/PNG images found in {class_path}. "
                    "Add real, correctly labelled images; synthetic placeholders are not used."
                )
            counts[split][class_name] = len(images)
            for image_path in images:
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if digest in seen_hashes:
                    prior_split, prior_path = seen_hashes[digest]
                    if prior_split != split:
                        raise ValueError(
                            f"Identical image content occurs in both {prior_split} and {split}: "
                            f"{prior_path} and {image_path}. Remove cross-split duplicates to avoid leakage."
                        )
                seen_hashes[digest] = (split, image_path)
    return counts


def build_model(architecture):
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    if architecture == "mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
        )
        backbone.trainable = False
        x = backbone(inputs, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.25)(x)
        outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    else:
        x = tf.keras.layers.RandomFlip("horizontal")(inputs)
        x = tf.keras.layers.RandomRotation(0.08)(x)
        for filters in (32, 64, 128):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.35)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=f"cattle_{architecture}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(dataset_root=DATASET_ROOT, architecture="cnn", epochs=15, batch_size=32):
    dataset_root = Path(dataset_root)
    if architecture not in {"cnn", "mobilenetv2"}:
        raise ValueError("Architecture must be 'cnn' or 'mobilenetv2'.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive integers.")
    counts = validate_dataset(dataset_root)
    preprocessing = "mobilenet_v2" if architecture == "mobilenetv2" else "rescale_0_1"
    train_data = build_image_dataset(
        dataset_root / "train", batch_size, preprocessing, shuffle=True
    )
    validation_data = build_image_dataset(
        dataset_root / "validation", batch_size, preprocessing, shuffle=False
    )
    model = build_model(architecture)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.3, min_lr=1e-6),
    ]
    history = model.fit(
        train_data, validation_data=validation_data, epochs=epochs, callbacks=callbacks
    )
    model.save(MODEL_PATH)
    metadata = {
        "architecture": architecture,
        "class_names": list(CLASS_NAMES),
        "image_size": list(IMAGE_SIZE),
        "preprocessing": preprocessing,
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "epochs_completed": len(history.history.get("loss", [])),
        "dataset_counts": counts,
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    with (MODEL_PATH.parent / "training_history.json").open("w", encoding="utf-8") as file:
        json.dump(history.history, file, indent=2)
    metrics = evaluate_model(MODEL_PATH, METADATA_PATH, dataset_root / "test")
    print(f"\nSaved trained model: {MODEL_PATH}")
    print(f"Test accuracy from {metrics['test_image_count']} held-out images: {metrics['accuracy']:.4f}")
    return model, history, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATASET_ROOT)
    parser.add_argument("--architecture", choices=("cnn", "mobilenetv2"), default="cnn")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.architecture == "mobilenetv2":
        print("MobileNetV2 uses ImageNet pretrained weights, downloaded by Keras if not cached.")
    train(args.data_dir, args.architecture, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
