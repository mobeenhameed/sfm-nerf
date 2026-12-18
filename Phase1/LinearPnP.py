import numpy as np


def _to_homogeneous(points):
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    return np.hstack((points, ones))


def linear_pnp(X_world, x_image, K):
    """
    Estimate camera pose from 2D-3D correspondences using linear least squares.

    Pose convention:
        P = K @ R @ [I | -C]
    Returns:
        C: (3, 1) camera center
        R: (3, 3) rotation
    """
    X_world = np.asarray(X_world, dtype=np.float64)
    x_image = np.asarray(x_image, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    if X_world.shape[0] < 6:
        raise ValueError("LinearPnP requires at least 6 correspondences.")
    if X_world.shape[0] != x_image.shape[0]:
        raise ValueError("X_world and x_image must have the same number of rows.")

    X_h = _to_homogeneous(X_world)
    x_h = _to_homogeneous(x_image)
    x_norm = (np.linalg.inv(K) @ x_h.T).T
    x_norm = x_norm / x_norm[:, 2:3]

    A = []
    for Xi, xi in zip(X_h, x_norm):
        u, v = xi[0], xi[1]
        X, Y, Z, W = Xi
        A.append([X, Y, Z, W, 0.0, 0.0, 0.0, 0.0, -u * X, -u * Y, -u * Z, -u * W])
        A.append([0.0, 0.0, 0.0, 0.0, X, Y, Z, W, -v * X, -v * Y, -v * Z, -v * W])

    A = np.asarray(A, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    P_tilde = Vt[-1].reshape(3, 4)

    R_tilde = P_tilde[:, :3]
    t_tilde = P_tilde[:, 3]

    U, S, Vt = np.linalg.svd(R_tilde)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = -R
        t_tilde = -t_tilde

    scale = np.mean(S)
    if scale < 1e-12:
        raise np.linalg.LinAlgError("Degenerate PnP configuration.")
    t = t_tilde / scale

    C = (-R.T @ t).reshape(3, 1)
    return C, R


def LinearPnP(X_world, x_image, K):
    """Assignment-style function alias."""
    return linear_pnp(X_world, x_image, K)
