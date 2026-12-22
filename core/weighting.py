"""Triangular tonal weights chosen for this mathematical model."""

import numpy as np


def calculate_weights(luminance):
    luminance = np.asarray(luminance, dtype=np.float64)
    if luminance.ndim != 1:
        raise ValueError("Luminance must have shape (n,).")
    if not np.isfinite(luminance).all() or np.any((luminance < 0) | (luminance > 1)):
        raise ValueError("Luminance must be finite and within [0, 1].")
    # Centers at L=0, 0.5, and 1 form a nonnegative partition of unity.
    doubled = 2.0 * luminance
    return np.column_stack((
        np.maximum(0.0, 1.0 - doubled),
        1.0 - np.abs(doubled - 1.0),
        np.maximum(0.0, doubled - 1.0),
    ))
