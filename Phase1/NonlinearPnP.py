import numpy as np
from scipy.optimize import least_squares


def _normalize_quaternion(q):
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(q)
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _rotation_matrix_to_quaternion(R):
    """
    Convert rotation matrix to quaternion in [w, x, y, z] format.
    """
    R = np.asarray(R, dtype=np.float64)
    trace = np.trace(R)

    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    return _normalize_quaternion(np.array([w, x, y, z], dtype=np.float64))


def _quaternion_to_rotation_matrix(q):
    """
    Convert quaternion [w, x, y, z] to a rotation matrix.
    """
    w, x, y, z = _normalize_quaternion(q)

    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z

    return np.array(
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
        ],
        dtype=np.float64,
    )


def _project_points(X_world, C, R, K):
    X_world = np.asarray(X_world, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64).reshape(3, 1)
    K = np.asarray(K, dtype=np.float64)

    X_h = np.hstack((X_world, np.ones((X_world.shape[0], 1), dtype=np.float64)))
    P = K @ R @ np.hstack((np.eye(3), -C))
    x_proj_h = (P @ X_h.T).T

    z = x_proj_h[:, 2:3]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)
    return x_proj_h[:, :2] / z


def nonlinear_pnp(X_world, x_image, K, C0, R0, max_nfev=200):
    """
    Refine pose (C, R) by minimizing reprojection error.

    Args:
        X_world: (N, 3) world points.
        x_image: (N, 2) image measurements in pixels.
        K: (3, 3) intrinsic matrix.
        C0: (3,) or (3,1) initial camera center.
        R0: (3, 3) initial rotation matrix.
        max_nfev: max optimizer evaluations.

    Returns:
        C_opt: (3, 1) refined camera center.
        R_opt: (3, 3) refined rotation matrix.
    """
    X_world = np.asarray(X_world, dtype=np.float64)
    x_image = np.asarray(x_image, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    C0 = np.asarray(C0, dtype=np.float64).reshape(3)
    R0 = np.asarray(R0, dtype=np.float64).reshape(3, 3)

    if X_world.shape[0] < 6:
        raise ValueError("NonlinearPnP requires at least 6 correspondences.")
    if X_world.shape[0] != x_image.shape[0]:
        raise ValueError("X_world and x_image must have the same number of rows.")

    q0 = _rotation_matrix_to_quaternion(R0)
    params0 = np.hstack((C0, q0))

    def residuals(params):
        C = params[:3]
        q = params[3:7]
        R = _quaternion_to_rotation_matrix(q)
        x_proj = _project_points(X_world, C, R, K)
        return (x_proj - x_image).reshape(-1)

    result = least_squares(
        residuals,
        params0,
        method="trf",
        max_nfev=max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )

    C_opt = result.x[:3].reshape(3, 1)
    R_opt = _quaternion_to_rotation_matrix(result.x[3:7])
    return C_opt, R_opt


def NonlinearPnP(X_world, x_image, K, C0, R0, **kwargs):
    """Assignment-style function alias."""
    return nonlinear_pnp(X_world, x_image, K, C0, R0, **kwargs)
