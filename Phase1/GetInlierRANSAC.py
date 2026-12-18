import numpy as np

from EstimateFundementalMatrix import estimate_F


def ransac(matches, m=100, e=0.1, max_pct=90):
    best_inliers = []
    best_count = 0

    if len(matches) < 8:
        return best_inliers

    for _ in range(m):
        corr = np.array(matches)[np.random.choice(len(matches), 8, replace=False)]
        F = estimate_F(corr)
        inliers = []

        for match in matches:
            x1 = np.append(match.src_point, 1.0)
            x2 = np.append(match.dst_point, 1.0)
            error = np.abs(x2.T @ F @ x1)
            if error < e:
                inliers.append(match)

        if best_count < len(inliers):
            best_count = len(inliers)
            best_inliers = inliers
        if len(best_inliers) >= len(matches)*max_pct:
            break

    return best_inliers