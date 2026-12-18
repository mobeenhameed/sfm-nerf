import numpy as np


def extract_camera_pose(E):
    """
    Extract the four possible camera poses (C, R) from an essential matrix.

    Returns:
        C_set: list of 3x1 camera centers
        R_set: list of 3x3 rotation matrices
    """
    E = np.asarray(E, dtype=np.float64)
    U, _, Vt = np.linalg.svd(E)

    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1

    W = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    C1 = U[:, 2]
    C2 = -U[:, 2]

    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt

    candidates = [
        (C1, R1),
        (C2, R1),
        (C1, R2),
        (C2, R2),
    ]

    C_set = []
    R_set = []
    for C, R in candidates:
        if np.linalg.det(R) < 0:
            R = -R
            C = -C
        C_set.append(C.reshape(3, 1))
        R_set.append(R)

    return C_set, R_set
