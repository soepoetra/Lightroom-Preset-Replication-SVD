"""Reproducible, corresponding training samples without image resizing."""

import numpy as np


def sample_corresponding(A0, B0, sample_count=100_000, seed=42):
    if A0.ndim != 2 or A0.shape[1] != 3 or A0.shape != B0.shape:
        raise ValueError("Training arrays must have identical nonempty (n, 3) shapes.")
    if len(A0) == 0 or sample_count <= 0 or seed < 0:
        raise ValueError("Training pixels and sample count must be positive; seed must be nonnegative.")
    count = min(sample_count, len(A0))
    if count == len(A0):
        return A0, B0
    indices = np.random.default_rng(seed).choice(len(A0), size=count, replace=False)
    return A0[indices], B0[indices]
