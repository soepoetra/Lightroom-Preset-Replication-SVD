"""Channel-major, nine-column feature expansion."""

import numpy as np


FEATURE_NAMES = ("R_ws", "R_wm", "R_wh", "G_ws", "G_wm", "G_wh", "B_ws", "B_wm", "B_wh")


def expand_features(rgb, weights):
    rgb = np.asarray(rgb, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3 or weights.shape != rgb.shape:
        raise ValueError("RGB and tonal weights must both have shape (n, 3).")
    # Keep normalized, nonlinear sRGB here. Each channel has three tonal features.
    return (rgb[:, :, None] * weights[:, None, :]).reshape(-1, 9)
