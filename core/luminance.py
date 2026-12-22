"""Relative luminance uses linear sRGB; transformation features do not."""

import numpy as np


def calculate_luminance(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("RGB pixels must have shape (n, 3).")
    if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)):
        raise ValueError("RGB components must be finite and normalized to [0, 1].")
    # Decode the sRGB transfer curve only for luminance calculation.
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
    return np.clip(luminance, 0.0, 1.0)
