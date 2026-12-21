"""Load the trained Keras classifier and predict a cattle image."""

import json
from pathlib import Path

import numpy as np

from src.preprocessing import CLASS_NAMES, prepare_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "model" / "cattle_model.keras"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "model" / "metadata.json"


def load_model_bundle(model_path=DEFAULT_MODEL_PATH, metadata_path=DEFAULT_METADATA_PATH):
    """Load a Keras model and its training-time class/preprocessing metadata."""
    import tensorflow as tf

    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Add a real labelled dataset "
            "and run `python -m src.train_model` first."
        )
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model metadata not found at {metadata_path}; retrain the model.")
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    class_names = metadata.get("class_names")
    if not isinstance(class_names, list) or set(class_names) != set(CLASS_NAMES):
        raise ValueError(f"Model metadata must contain exactly these classes: {', '.join(CLASS_NAMES)}.")
    model = tf.keras.models.load_model(model_path)
    if int(model.output_shape[-1]) != len(class_names):
        raise ValueError("Model output does not match the class labels in its metadata.")
    return model, metadata


def predict_image(image_source, model=None, metadata=None):
    """Return the predicted label and per-class probabilities; no fallback predictions."""
    if model is None or metadata is None:
        model, metadata = load_model_bundle()
    class_names = metadata["class_names"]
    batch = prepare_image(image_source, metadata.get("preprocessing", "rescale_0_1"))
    probabilities = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)
    if probabilities.shape != (len(class_names),) or not np.isfinite(probabilities).all():
        raise ValueError("The model returned invalid prediction probabilities.")
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-3):
        raise ValueError("The model output is not a valid probability distribution.")
    index = int(np.argmax(probabilities))
    return {
        "label": class_names[index],
        "confidence": float(probabilities[index]),
        "probabilities": {name: float(probabilities[i]) for i, name in enumerate(class_names)},
    }
