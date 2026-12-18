import numpy as np
from scipy.sparse import lil_matrix


def build_visibility_matrix(
    camera_indices,
    point_indices,
    n_cameras=None,
    n_points=None,
    camera_param_dim=6,
    point_param_dim=3,
    residual_dim=2,
):
    """
    Build sparse Jacobian visibility structure for bundle adjustment.

    Each observation contributes `residual_dim` residual rows (typically 2: u, v).
    A residual depends only on one camera block and one 3D point block.
    """
    camera_indices = np.asarray(camera_indices, dtype=np.int32).reshape(-1)
    point_indices = np.asarray(point_indices, dtype=np.int32).reshape(-1)
    if camera_indices.shape[0] != point_indices.shape[0]:
        raise ValueError("camera_indices and point_indices must have the same length.")

    n_obs = camera_indices.shape[0]
    if n_obs == 0:
        raise ValueError("At least one observation is required.")

    if n_cameras is None:
        n_cameras = int(np.max(camera_indices)) + 1
    if n_points is None:
        n_points = int(np.max(point_indices)) + 1

    rows = residual_dim * n_obs
    cols = camera_param_dim * n_cameras + point_param_dim * n_points
    A = lil_matrix((rows, cols), dtype=np.uint8)

    for obs_id, (cam_id, pt_id) in enumerate(zip(camera_indices, point_indices)):
        r0 = residual_dim * obs_id
        cam_c0 = camera_param_dim * cam_id
        pt_c0 = camera_param_dim * n_cameras + point_param_dim * pt_id

        A[r0 : r0 + residual_dim, cam_c0 : cam_c0 + camera_param_dim] = 1
        A[r0 : r0 + residual_dim, pt_c0 : pt_c0 + point_param_dim] = 1

    return A


def build_observation_matrix(camera_indices, point_indices, n_cameras=None, n_points=None):
    """
    Build a dense binary camera-point visibility matrix V (n_cameras x n_points).
    V[i, j] = 1 if point j is observed by camera i, else 0.
    """
    camera_indices = np.asarray(camera_indices, dtype=np.int32).reshape(-1)
    point_indices = np.asarray(point_indices, dtype=np.int32).reshape(-1)
    if camera_indices.shape[0] != point_indices.shape[0]:
        raise ValueError("camera_indices and point_indices must have the same length.")

    if n_cameras is None:
        n_cameras = int(np.max(camera_indices)) + 1
    if n_points is None:
        n_points = int(np.max(point_indices)) + 1

    V = np.zeros((n_cameras, n_points), dtype=np.uint8)
    V[camera_indices, point_indices] = 1
    return V


def BuildVisibilityMatrix(camera_indices, point_indices, n_cameras=None, n_points=None, **kwargs):
    """
    Assignment-style alias.

    Set return_observation_matrix=True in kwargs to get dense binary V instead.
    """
    return_observation_matrix = kwargs.pop("return_observation_matrix", False)
    if kwargs:
        unknown = ", ".join(sorted(kwargs.keys()))
        raise ValueError(f"Unknown keyword arguments: {unknown}")

    if return_observation_matrix:
        return build_observation_matrix(camera_indices, point_indices, n_cameras, n_points)
    return build_visibility_matrix(camera_indices, point_indices, n_cameras, n_points)
