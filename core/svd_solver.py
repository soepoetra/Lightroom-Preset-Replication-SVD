"""Explicit float64 least squares from reduced SVD components."""

import numpy as np


def solve_svd(A, B):
    """Return (X, diagnostics) minimizing ||A X - B||_F squared.

    Singular values below the numerical tolerance are discarded, including
    all singular values for a zero matrix. No full pseudoinverse is allocated.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[0]:
        raise ValueError("SVD inputs must be matrices with equal row counts.")
    if min(A.shape) == 0 or B.shape[1] == 0:
        raise ValueError("SVD input matrices must be nonempty.")
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("SVD input matrices must contain finite values.")
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    tolerance = float(max(A.shape) * np.finfo(np.float64).eps * S.max())
    retained = S > tolerance
    inverse = np.zeros_like(S)
    inverse[retained] = 1.0 / S[retained]
    # X = V Sigma+ U^T B; scaled rows replace an explicit diagonal matrix.
    X = Vt.T @ (inverse[:, None] * (U.T @ B))
    return X, {
        "design_shape": A.shape,
        "target_shape": B.shape,
        "matrix_shape": X.shape,
        "singular_values": S,
        "rank": int(np.count_nonzero(retained)),
        "tolerance": tolerance,
    }
