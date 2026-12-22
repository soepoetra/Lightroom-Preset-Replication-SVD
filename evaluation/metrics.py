"""All-pixel RGB error on normalized, quantized images."""

import numpy as np
from skimage.color import rgb2lab

from core.luminance import calculate_luminance


def calculate_mse(predicted, reference):
    """Mean squared RGB error in [0, 1], using every pixel and channel.

    Fixed-size blocks limit temporary memory without sampling the images.
    The caller supplies the reloaded, quantized output image.
    """
    predicted = np.asarray(predicted)
    reference = np.asarray(reference)
    if predicted.shape != reference.shape or predicted.size == 0:
        raise ValueError("Evaluation images must have identical, nonempty shapes.")
    if predicted.ndim < 2 or predicted.shape[-1] != 3:
        raise ValueError("Evaluation arrays must contain three RGB channels.")
    predicted = predicted.reshape(-1, 3)
    reference = reference.reshape(-1, 3)
    squared_error = 0.0
    for offset in range(0, len(predicted), 100_000):
        first = np.asarray(predicted[offset:offset + 100_000], dtype=np.float64)
        second = np.asarray(reference[offset:offset + 100_000], dtype=np.float64)
        if (not np.isfinite(first).all() or not np.isfinite(second).all()
                or np.any((first < 0) | (first > 1))
                or np.any((second < 0) | (second > 1))):
            raise ValueError("Evaluation RGB must be finite and normalized to [0, 1].")
        difference = first - second
        squared_error += float(np.sum(difference * difference, dtype=np.float64))
    return squared_error / predicted.size


def _prepare_rgb_pair(predicted, reference):
    """Check matching RGB shapes; validate numeric values one batch at a time."""
    predicted = np.asarray(predicted)
    reference = np.asarray(reference)
    if predicted.shape != reference.shape or predicted.size == 0:
        raise ValueError("Evaluation images must have identical, nonempty shapes.")
    if predicted.ndim < 2 or predicted.shape[-1] != 3:
        raise ValueError("Evaluation arrays must contain three RGB channels.")
    return predicted.reshape(-1, 3), reference.reshape(-1, 3)


def _normalized_rgb_block(pixels):
    pixels = np.asarray(pixels, dtype=np.float64)
    if not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 1)):
        raise ValueError("Evaluation RGB must be finite and normalized to [0, 1].")
    return pixels


def calculate_luminance_mse(original, predicted, reference, batch_size=100_000):
    """Return 100 bins of RGB MSE, grouped by original A1 relative luminance.

    Intervals are [lower, upper), with L=1 included in the last interval.
    Every pixel is counted. Empty intervals have NaN MSE, not zero error.
    """
    original = np.asarray(original)
    if original.shape != np.asarray(predicted).shape:
        raise ValueError("Original and evaluation images must have identical shapes.")
    predicted, reference = _prepare_rgb_pair(predicted, reference)
    original = original.reshape(-1, 3)
    if batch_size <= 0:
        raise ValueError("Evaluation batch size must be positive.")
    edges = np.linspace(0.0, 1.0, 101)
    counts = np.zeros(100, dtype=np.int64)
    error_sums = np.zeros(100, dtype=np.float64)
    for offset in range(0, len(original), batch_size):
        # Use luminance of the ORIGINAL testing image, not either edited image.
        luminance = calculate_luminance(original[offset:offset + batch_size])
        bin_indices = np.searchsorted(edges, luminance, side="right") - 1
        bin_indices = np.minimum(bin_indices, 99)  # Include exact white (L=1).
        first = _normalized_rgb_block(predicted[offset:offset + batch_size])
        second = _normalized_rgb_block(reference[offset:offset + batch_size])
        pixel_mse = np.mean((first - second) ** 2, axis=1)
        counts += np.bincount(bin_indices, minlength=100)
        error_sums += np.bincount(bin_indices, weights=pixel_mse, minlength=100)
    bin_mse = np.full(100, np.nan, dtype=np.float64)
    np.divide(error_sums, counts, out=bin_mse, where=counts > 0)
    return {
        "bin_lower": edges[:-1],
        "bin_upper": edges[1:],
        "bin_center": (edges[:-1] + edges[1:]) / 2.0,
        "pixel_count": counts,
        "mse": bin_mse,
    }


def calculate_mean_delta_e(predicted, reference, batch_size=100_000):
    """Mean CIE76 distance in CIELAB, using sRGB, D65, and the 2-degree observer."""
    predicted, reference = _prepare_rgb_pair(predicted, reference)
    if batch_size <= 0:
        raise ValueError("Evaluation batch size must be positive.")
    total_delta_e = 0.0
    for offset in range(0, len(predicted), batch_size):
        first = _normalized_rgb_block(predicted[offset:offset + batch_size])
        second = _normalized_rgb_block(reference[offset:offset + batch_size])
        # rgb2lab accepts nonlinear normalized sRGB and performs its own decoding.
        lab_first = rgb2lab(first, illuminant="D65", observer="2", channel_axis=-1)
        lab_second = rgb2lab(second, illuminant="D65", observer="2", channel_axis=-1)
        difference = lab_first - lab_second
        delta_e = np.sqrt(np.sum(difference ** 2, axis=1))
        total_delta_e += float(np.sum(delta_e, dtype=np.float64))
    return total_delta_e / len(predicted)
