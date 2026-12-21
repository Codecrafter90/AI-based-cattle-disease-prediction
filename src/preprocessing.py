"""Shared image loading and preprocessing for training and inference."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = (224, 224)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = ("Healthy", "Lumpy_Skin_Disease")


def resize_image(image):
    """Resize an RGB image with the same OpenCV interpolation in both pipelines."""
    resized = cv2.resize(
        np.asarray(image), (IMAGE_SIZE[1], IMAGE_SIZE[0]), interpolation=cv2.INTER_LINEAR
    )
    return resized.astype(np.float32, copy=False)


def load_image(image_source):
    """Open a path, byte stream, or PIL image and return an EXIF-corrected RGB image."""
    try:
        image = image_source.copy() if isinstance(image_source, Image.Image) else Image.open(image_source)
        return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ValueError(f"Could not read this image: {exc}") from exc


def prepare_image(image_source, preprocessing="rescale_0_1"):
    """Return one float32 batch using the normalization selected at training."""
    image = load_image(image_source)
    array = resize_image(image)
    if preprocessing == "mobilenet_v2":
        array = (array / 127.5) - 1.0
    elif preprocessing == "rescale_0_1":
        array /= 255.0
    else:
        raise ValueError(f"Unsupported preprocessing mode: {preprocessing}")
    return np.expand_dims(array, axis=0)


def build_image_dataset(directory, batch_size, preprocessing, shuffle):
    """Build batches with the same Pillow decode/resize and normalization as prediction."""
    import tensorflow as tf

    directory = Path(directory)
    paths = []
    labels = []
    for label, class_name in enumerate(CLASS_NAMES):
        images = list_images(directory / class_name)
        paths.extend(str(path) for path in images)
        labels.extend([label] * len(images))
    if not paths:
        raise ValueError(f"No supported images found in {directory}.")
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)

    def decode_and_normalize(path, label):
        def decode(file_path):
            image = load_image(file_path.numpy().decode("utf-8"))
            return resize_image(image)

        image = tf.py_function(decode, [path], Tout=tf.float32)
        image.set_shape((*IMAGE_SIZE, 3))
        if preprocessing == "mobilenet_v2":
            image = (image / 127.5) - 1.0
        elif preprocessing == "rescale_0_1":
            image /= 255.0
        else:
            raise ValueError(f"Unsupported preprocessing mode: {preprocessing}")
        return image, label

    return (
        dataset.map(decode_and_normalize, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def list_images(directory):
    """Return supported image paths directly inside a class directory."""
    path = Path(directory)
    if not path.is_dir():
        return []
    return sorted(
        item for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
    )
