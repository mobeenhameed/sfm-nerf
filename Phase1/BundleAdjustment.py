import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from BuildVisibilityMatrix import build_visibility_matrix


def _rotmat_to_rotvec(R):
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    rotvec, _ = cv2.Rodrigues(R)
    return rotvec.reshape(3)


def _rotvec_to_rotmat(r):
    r = np.asarray(r, dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(r)
    return R


def _project_points(points_3d, cam_params, K):
    """
    Project points with pose convention:
        P = K @ R @ [I | -C]
    where cam_params = [rx, ry, rz, Cx, Cy, Cz].
    """
    rvec = cam_params[:3]
    C = cam_params[3:6].reshape(3, 1)
    R = _rotvec_to_rotmat(rvec)

    X = np.asarray(points_3d, dtype=np.float64)
    X_cam = (R @ (X.T - C)).T
    x_h = (K @ X_cam.T).T

    z = x_h[:, 2:3]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)
    return x_h[:, :2] / z


def _pack_camera_params(C_set, R_set):
    C_set = [np.asarray(C, dtype=np.float64).reshape(3) for C in C_set]
    R_set = [np.asarray(R, dtype=np.float64).reshape(3, 3) for R in R_set]
    cam_params = np.zeros((len(C_set), 6), dtype=np.float64)
    for i, (C, R) in enumerate(zip(C_set, R_set)):
        cam_params[i, :3] = _rotmat_to_rotvec(R)
        cam_params[i, 3:6] = C
    return cam_params


def _unpack_camera_params(cam_params):
    C_set = []
    R_set = []
    for i in range(cam_params.shape[0]):
        R = _rotvec_to_rotmat(cam_params[i, :3])
        C = cam_params[i, 3:6].reshape(3, 1)
        R_set.append(R)
        C_set.append(C)
    return C_set, R_set


def bundle_adjustment(
    C_set,
    R_set,
    points_3d,
    camera_indices,
    point_indices,
    points_2d,
    K,
    fixed_camera_indices=(0,),
    loss="huber",
    f_scale=1.0,
    max_nfev=500,
    verbose=0,
    return_result=False,
):
    """
    Sparse bundle adjustment with Jacobian sparsity.

    Args:
        C_set, R_set: initial camera poses (lists of length n_cameras).
        points_3d: (n_points, 3) initial 3D points.
        camera_indices: (n_obs,) camera id for each observation.
        point_indices: (n_obs,) point id for each observation.
        points_2d: (n_obs, 2) measured image points.
        K: (3, 3) camera intrinsics (shared by all cameras).
        fixed_camera_indices: iterable of camera ids to keep fixed.
        loss/f_scale: robust least-squares options.
        return_result: if True, also return scipy OptimizeResult.

    Returns:
        C_opt, R_opt, X_opt (and optionally optimize result).
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    points_3d = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    camera_indices = np.asarray(camera_indices, dtype=np.int32).reshape(-1)
    point_indices = np.asarray(point_indices, dtype=np.int32).reshape(-1)
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)

    if not (camera_indices.shape[0] == point_indices.shape[0] == points_2d.shape[0]):
        raise ValueError("camera_indices, point_indices, and points_2d must have the same length.")

    n_cameras = len(C_set)
    n_points = points_3d.shape[0]
    if n_cameras != len(R_set):
        raise ValueError("C_set and R_set must have the same length.")
    if np.max(camera_indices) >= n_cameras or np.min(camera_indices) < 0:
        raise ValueError("camera_indices contains invalid camera id.")
    if np.max(point_indices) >= n_points or np.min(point_indices) < 0:
        raise ValueError("point_indices contains invalid point id.")

    cam_params_full0 = _pack_camera_params(C_set, R_set)
    fixed_camera_indices = sorted(set(int(i) for i in fixed_camera_indices))
    fixed_camera_mask = np.zeros(n_cameras, dtype=bool)
    for cid in fixed_camera_indices:
        if cid < 0 or cid >= n_cameras:
            raise ValueError(f"Invalid fixed camera id: {cid}")
        fixed_camera_mask[cid] = True

    variable_camera_ids = np.where(~fixed_camera_mask)[0]
    camera_id_to_var = {cid: i for i, cid in enumerate(variable_camera_ids)}

    x0 = np.hstack((cam_params_full0[variable_camera_ids].ravel(), points_3d.ravel()))
    n_var_cams = len(variable_camera_ids)

    obs_is_var_cam = np.array([cid in camera_id_to_var for cid in camera_indices], dtype=bool)
    cam_idx_var = np.array([camera_id_to_var.get(cid, -1) for cid in camera_indices], dtype=np.int32)

    if obs_is_var_cam.any() and n_var_cams > 0:
        cam_indices_for_sparsity = cam_idx_var[obs_is_var_cam]
        pt_indices_for_sparsity = point_indices[obs_is_var_cam]
        A_var = build_visibility_matrix(
            cam_indices_for_sparsity,
            pt_indices_for_sparsity,
            n_cameras=n_var_cams,
            n_points=n_points,
            camera_param_dim=6,
            point_param_dim=3,
            residual_dim=2,
        )
    else:
        A_var = None

    n_obs = points_2d.shape[0]
    n_cols = 6 * n_var_cams + 3 * n_points
    A = lil_matrix((2 * n_obs, n_cols), dtype=np.uint8)

    if A_var is not None:
        row_ids = np.where(obs_is_var_cam)[0]
        for local_i, obs_i in enumerate(row_ids):
            A[2 * obs_i : 2 * obs_i + 2, :] = A_var[2 * local_i : 2 * local_i + 2, :]

    for obs_i, pt_id in enumerate(point_indices):
        c0 = 6 * n_var_cams + 3 * pt_id
        A[2 * obs_i : 2 * obs_i + 2, c0 : c0 + 3] = 1

    def unpack_state(x):
        cam_var = x[: 6 * n_var_cams].reshape(n_var_cams, 6) if n_var_cams > 0 else np.zeros((0, 6))
        pts = x[6 * n_var_cams :].reshape(n_points, 3)
        cam_full = cam_params_full0.copy()
        cam_full[variable_camera_ids] = cam_var
        return cam_full, pts

    def residuals(x):
        cam_full, pts = unpack_state(x)
        pts_obs = pts[point_indices]
        proj = np.zeros((n_obs, 2), dtype=np.float64)
        for cid in np.unique(camera_indices):
            mask = camera_indices == cid
            proj[mask] = _project_points(pts_obs[mask], cam_full[cid], K)
        return (proj - points_2d).reshape(-1)

    result = least_squares(
        residuals,
        x0,
        jac_sparsity=A.tocsr(),
        method="trf",
        loss=loss,
        f_scale=f_scale,
        max_nfev=max_nfev,
        verbose=verbose,
    )

    cam_opt, X_opt = unpack_state(result.x)
    C_opt, R_opt = _unpack_camera_params(cam_opt)

    if return_result:
        return C_opt, R_opt, X_opt, result
    return C_opt, R_opt, X_opt


def BundleAdjustment(
    C_set,
    R_set,
    points_3d,
    camera_indices,
    point_indices,
    points_2d,
    K,
    **kwargs,
):
    """Assignment-style function alias."""
    return bundle_adjustment(C_set, R_set, points_3d, camera_indices, point_indices, points_2d, K, **kwargs)
