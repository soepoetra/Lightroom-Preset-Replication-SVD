"""Training and batch prediction with the same nine-feature model."""

from time import perf_counter

import numpy as np

from core.features import expand_features
from core.luminance import calculate_luminance
from core.sampling import sample_corresponding
from core.svd_solver import solve_svd
from core.weighting import calculate_weights


def train(A0, B0, sample_count=100_000, seed=42):
    """Return (9-by-3 X, statistics); no testing reference is accepted."""
    start = perf_counter()
    sampled_A, sampled_B = sample_corresponding(A0, B0, sample_count, seed)
    luminance = calculate_luminance(sampled_A)
    weights = calculate_weights(luminance)
    expanded = expand_features(sampled_A, weights)
    X, statistics = solve_svd(expanded, sampled_B)
    statistics.update({
        "training_seconds": perf_counter() - start,
        "training_pixels": len(A0),
        "sampled_pixels": len(sampled_A),
        "sample_shape": sampled_A.shape,
        "luminance_shape": luminance.shape,
        "weights_shape": weights.shape,
        "seed": seed,
    })
    return X, statistics


def predict(A1, X, batch_size=100_000):
    """Return (raw float64 predictions, statistics), preserving every pixel.

    Only the current batch has an expanded (batch_size, 9) feature matrix.
    No SVD or testing reference participates in prediction.
    """
    A1 = np.asarray(A1)
    X = np.asarray(X, dtype=np.float64)
    if A1.ndim != 2 or A1.shape[1] != 3 or len(A1) == 0:
        raise ValueError("Testing RGB must have nonempty shape (n, 3).")
    if X.shape != (9, 3) or not np.isfinite(X).all():
        raise ValueError("The transformation matrix must be finite with shape (9, 3).")
    if batch_size <= 0:
        raise ValueError("Prediction batch size must be positive.")
    start = perf_counter()
    output = np.empty((len(A1), 3), dtype=np.float64)
    for offset in range(0, len(A1), batch_size):
        rgb = A1[offset:offset + batch_size]
        weights = calculate_weights(calculate_luminance(rgb))
        output[offset:offset + batch_size] = expand_features(rgb, weights) @ X
    return output, {
        "prediction_seconds": perf_counter() - start,
        "predicted_pixels": len(A1),
        "batch_size": batch_size,
    }
