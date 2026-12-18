import numpy as np

def estimate_F(matches):
    if len(matches) < 8:
        raise ValueError("At least 8 correspondences are required to estimate F.")

    A = []
    for m in matches:
        x, y = m.src_point
        x_p, y_p = m.dst_point
        row = [x * x_p, x * y_p, x, y * x_p, y * y_p, y, x_p, y_p, 1]
        A.append(row)
    A = np.array(A, dtype=np.float64)

    _, _, Vt = np.linalg.svd(A)
    f = Vt[-1]
    F = np.array([
        [f[0], f[3], f[6]],
        [f[1], f[4], f[7]],
        [f[2], f[5], f[8]]
    ])
    

    U, S, Vt = np.linalg.svd(F)
    S[-1] = 0.0
    F = U @ np.diag(S) @ Vt

    return F
