import numpy as np

def triangulate(matches, pose1, pose2, K):
    world = []
    ids = []
    image = []
    C1, R1 = pose1
    C2, R2 = pose2

    P1 = K @ np.hstack((R1, -R1 @ C1.reshape((3, 1))))
    P2 = K @ np.hstack((R2, -R2 @ C2.reshape((3, 1))))

    for m in matches:
        p1, p2 = m.src_point, m.dst_point
        x, y = p1
        x_p, y_p = p2

        A = np.array([
            x * P1[2] - P1[0],
            y * P1[2] - P1[1],
            x_p * P2[2] - P2[0],
            y_p * P2[2] - P2[1]
        ])

        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        world.append(X[:3]/X[3])
        ids.append(m.id)
        image.append(p2)

    return np.array(world), image, ids