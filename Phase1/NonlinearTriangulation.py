import numpy as np
from scipy import optimize

def one(orig, X, P):
    return (orig - (P[:2]@X)/(P[2]@X))

def residuals(X, P1, P2, orig_1, orig_2):
    return np.hstack([one(orig_1, X, P1), one(orig_2, X, P2)])

def refine(X, pose1, pose2, matches, K):
    C1, R1 = pose1
    C2, R2 = pose2
    P1 = K @ np.hstack((R1, -R1 @ C1.reshape((3, 1))))
    P2 = K @ np.hstack((R2, -R2 @ C2.reshape((3, 1))))
    refined = []

    for i in range(len(X)):
        orig_1 = matches[i].src_point
        orig_2 = matches[i].dst_point
        o = optimize.least_squares(residuals, np.append(X[i], 1), method='lm', args=[P1, P2, orig_1, orig_2])
        refined.append(o.x[:3]/o.x[3])

    return refined