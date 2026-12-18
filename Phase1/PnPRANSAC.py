import numpy as np

from LinearPnP import linear_pnp


def _project_points(X_world, C, R, K):
    X_world = np.asarray(X_world, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    X_h = np.hstack((X_world, np.ones((X_world.shape[0], 1), dtype=np.float64)))
    P = K @ np.hstack((R, -R @ C.reshape(3,1)))
    x_proj_h = (P @ X_h.T).T
    z = x_proj_h[:, 2:3]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)
    x_proj = x_proj_h[:, :2] / z
    return x_proj


def pnp_ransac(
    X_world,
    x_image,
    K,
    iterations=10000,
    threshold=50.0,
    sample_size=12,
    random_state=7,
    return_inliers=False,
):
    """
    Robustly estimate pose (C, R) with PnP inside RANSAC.

    Inlier test is Euclidean reprojection error in pixel units.
    """
    X_world = np.asarray(X_world, dtype=np.float64)
    x_image = np.asarray(x_image, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    n = X_world.shape[0]
    if sample_size < 6:
        raise ValueError("sample_size must be at least 6 for linear PnP.")
    if n < sample_size:
        raise ValueError("Not enough correspondences for PnP RANSAC.")
    if X_world.shape[0] != x_image.shape[0]:
        raise ValueError("X_world and x_image must have the same number of rows.")

    rng = np.random.default_rng(random_state)

    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    best_mean_error = np.inf
    best_C = None
    best_R = None

    for _ in range(iterations):
        idx = rng.choice(n, size=sample_size, replace=False)
        X_sample = X_world[idx]
        x_sample = x_image[idx]
        # print(f'X_sample: {X_sample}, x_sample: {x_sample}')

        try:
            C_candidate, R_candidate = linear_pnp(X_sample, x_sample, K)
        except (np.linalg.LinAlgError, ValueError):
            continue

        x_proj = _project_points(X_world, C_candidate, R_candidate, K)
        errors = np.linalg.norm(x_proj - x_image, axis=1)
        depth = (X_world - C_candidate.ravel()) @ R_candidate[2]
        inlier_mask = (errors < threshold) & (depth > 0)
        inlier_count = int(np.sum(inlier_mask))
        mean_error = float(np.mean(errors[inlier_mask])) if inlier_count > 0 else np.inf

        is_better = inlier_count > best_count
        if inlier_count == best_count and mean_error < best_mean_error:
            is_better = True

        if is_better:
            best_count = inlier_count
            best_mean_error = mean_error
            best_mask = inlier_mask
            best_C = C_candidate
            best_R = R_candidate

    if best_count >= 6:
        try:
            fitted_C, fitted_R = linear_pnp(X_world[best_mask], x_image[best_mask], K)
            errors = np.linalg.norm(_project_points(X_world, fitted_C, fitted_R, K) - x_image, axis=1)
            depth = (X_world - fitted_C.ravel()) @ fitted_R[2]
            fitted_mask = (errors < threshold) & (depth > 0)
            fitted_count = np.count_nonzero(fitted_mask)
            if fitted_count > best_count or (fitted_count == best_count and errors[fitted_mask].mean() < best_mean_error):
                best_C, best_R, best_mask = fitted_C, fitted_R, fitted_mask
        except (np.linalg.LinAlgError, ValueError):
            pass
    else:
        raise RuntimeError("PnP RANSAC failed to find a valid pose.")

    if return_inliers:
        return best_C, best_R, best_mask
    return best_C, best_R


def PnPRANSAC(X_world, x_image, K, **kwargs):
    """Assignment-style function alias."""
    return pnp_ransac(X_world, x_image, K, **kwargs)
