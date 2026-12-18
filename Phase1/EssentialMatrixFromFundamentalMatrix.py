import numpy as np


def essential_matrix_from_fundamental_matrix(F, K):
    """
    Estimate essential matrix from fundamental matrix and intrinsics.

    E = K^T F K, followed by singular-value correction to (1, 1, 0).
    """
    F = np.asarray(F, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    E = K.T @ F @ K

    U, _, Vt = np.linalg.svd(E)
    E = U @ np.diag([1.0, 1.0, 0.0]) @ Vt

    return E


def estimate_E(F, K):
    """Convenience alias used by some wrappers."""
    return essential_matrix_from_fundamental_matrix(F, K)
