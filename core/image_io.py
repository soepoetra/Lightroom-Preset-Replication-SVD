"""RGB image loading and quantized JPEG/PNG reconstruction."""

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


def load_image(path):
    """Return (normalized float64 pixels, height, width), in row-major order."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")
    try:
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read image '{path}': {exc}") from exc
    height, width = pixels.shape[:2]
    return pixels.reshape(-1, 3), height, width


def validate_pair(first_shape, second_shape, name):
    if first_shape != second_shape:
        raise ValueError(
            f"{name} dimensions must match (height, width): "
            f"{first_shape} versus {second_shape}. No resizing is performed."
        )


def save_image(predicted_rgb, height, width, path):
    """Clip, round to uint8, and save JPEG or PNG according to the extension."""
    extension = Path(path).suffix.lower()
    if extension not in (".jpg", ".jpeg", ".png"):
        raise ValueError("Output image extension must be .jpg, .jpeg, or .png.")
    pixels = np.asarray(predicted_rgb)
    if pixels.shape != (height * width, 3):
        raise ValueError("Predicted pixels do not match the requested image dimensions.")
    if not np.isfinite(pixels).all():
        raise ValueError("Predicted pixels must be finite.")
    pixels = np.round(np.clip(pixels, 0.0, 1.0) * 255).astype(np.uint8)
    image = Image.fromarray(pixels.reshape(height, width, 3))
    if extension in (".jpg", ".jpeg"):
        image.save(path, format="JPEG", quality=95, subsampling=0)
    else:
        image.save(path, format="PNG")
