"""Temporary known-model data used only by automated tests."""

from pathlib import Path

import numpy as np

from core.image_io import save_image
from core.luminance import calculate_luminance
from core.weighting import calculate_weights


TONAL_MATRICES = np.array([
    [[0.78, 0.02, 0.01], [0.03, 0.84, 0.02], [0.01, 0.04, 0.88]],
    [[0.90, 0.02, 0.01], [0.02, 0.88, 0.01], [0.01, 0.02, 0.85]],
    [[0.82, 0.01, 0.02], [0.02, 0.86, 0.02], [0.01, 0.01, 0.91]],
], dtype=np.float64)


def synthetic_transform(rgb):
    """Evaluate a known instance of the proposed model without feature expansion."""
    weights = calculate_weights(calculate_luminance(rgb))
    return sum(weights[:, tone, None] * (rgb @ TONAL_MATRICES[tone]) for tone in range(3))


def generate_dataset(output, seed=123, image_format="jpg"):
    if image_format not in ("jpg", "png"):
        raise ValueError("Synthetic image format must be jpg or png.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for original, edited, height, width in (
        (f"A0.{image_format}", f"B0.{image_format}", 128, 160),
        (f"A1.{image_format}", f"B1_ref.{image_format}", 96, 144),
    ):
        # Uniform random RGB provides color variation, not natural photographs.
        rgb = rng.integers(0, 256, size=(height * width, 3)).astype(np.float64) / 255.0
        save_image(rgb, height, width, output / original)
        save_image(synthetic_transform(rgb), height, width, output / edited)
    known_X = TONAL_MATRICES.transpose(1, 0, 2).reshape(9, 3)
    np.save(output / "known_X.npy", known_X)
    return output
