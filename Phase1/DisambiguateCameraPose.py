import numpy as np


def disambiguate(point_list, c_list, r_list):
    best_n = 0
    best_idx = 0
    i = 0
    for C, R, points in zip(c_list, r_list, point_list):
        n = 0
        R_ = np.identity(3)
        C_ = np.zeros((1, 3))
        for X in points:
            z1 = R[2] @ (X[:3] - C.reshape(3,))
            z2 = R_[2] @ (X[:3] - C_.reshape(3,))
            if z1 > 0 and z2 > 0:
                n += 1

        if n > best_n:
            best_n = n
            best_idx = i
        i += 1

    return best_idx