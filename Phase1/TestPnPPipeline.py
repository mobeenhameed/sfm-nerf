import os
from pathlib import Path
import numpy as np
import cv2

from LinearPnP import LinearPnP
from PnPRANSAC import PnPRANSAC
from NonlinearPnP import NonlinearPnP


def _axis_angle_to_rot(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    n = np.linalg.norm(axis)
    if n < 1e-15:
        return np.eye(3, dtype=np.float64)
    x, y, z = axis / n
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _project_points(X_world, C, R, K):
    X_h = np.hstack((X_world, np.ones((X_world.shape[0], 1), dtype=np.float64)))
    P = K @ R @ np.hstack((np.eye(3), -C.reshape(3, 1)))
    x_h = (P @ X_h.T).T
    x = x_h[:, :2] / x_h[:, 2:3]
    return x


def _rotation_error_deg(R_est, R_gt):
    R_rel = R_est @ R_gt.T
    trace = np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def _reprojection_rmse(X_world, x_obs, C, R, K):
    x_proj = _project_points(X_world, C, R, K)
    err = np.linalg.norm(x_proj - x_obs, axis=1)
    return float(np.sqrt(np.mean(err**2)))


def _to_int_point(pt, w, h):
    x = int(np.clip(np.round(pt[0]), 0, w - 1))
    y = int(np.clip(np.round(pt[1]), 0, h - 1))
    return x, y


def _save_hist_image(series, output_path, width=1100, height=700, bins=30):
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    margin_left, margin_right, margin_top, margin_bottom = 70, 30, 40, 60
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    cv2.rectangle(
        img,
        (margin_left, margin_top),
        (margin_left + plot_w, margin_top + plot_h),
        (230, 230, 230),
        1,
    )

    max_x = 1e-6
    max_y = 1
    hists = []
    for _, values, _ in series:
        hist, edges = np.histogram(values, bins=bins)
        hists.append((hist, edges))
        max_x = max(max_x, float(edges[-1]))
        max_y = max(max_y, int(np.max(hist)))

    for si, ((label, _, color), (hist, edges)) in enumerate(zip(series, hists)):
        for i in range(len(hist)):
            x0 = margin_left + int((edges[i] / max_x) * plot_w)
            x1 = margin_left + int((edges[i + 1] / max_x) * plot_w)
            y1 = margin_top + plot_h
            y0 = y1 - int((hist[i] / max_y) * plot_h)
            cv2.rectangle(img, (x0, y0), (max(x0 + 1, x1), y1), color, -1)
        cv2.putText(img, label, (margin_left + 10, margin_top + 25 + 24 * si),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    cv2.putText(img, "Reprojection Error (pixels)", (margin_left + plot_w // 2 - 130, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "Count", (10, margin_top + plot_h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "Synthetic PnP Error Histogram", (margin_left, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.imwrite(output_path, img)


def _save_visualizations(viz, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    x_corrupt = viz["x_corrupt"]
    inliers = viz["inliers"]
    x_lin_proj = viz["x_lin_proj"]
    x_ransac_proj = viz["x_ransac_proj"]
    x_nl_proj = viz["x_nl_proj"]

    inlier_idx = np.where(inliers)[0].tolist()
    outlier_idx = np.where(~inliers)[0].tolist()
    w, h = 1280, 960
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    for idx in outlier_idx:
        cv2.circle(canvas, _to_int_point(x_corrupt[idx], w, h), 2, (30, 30, 220), -1)
    for idx in inlier_idx:
        cv2.circle(canvas, _to_int_point(x_corrupt[idx], w, h), 2, (220, 120, 20), -1)
        cv2.drawMarker(canvas, _to_int_point(x_ransac_proj[idx], w, h), (40, 180, 40),
                       markerType=cv2.MARKER_TILTED_CROSS, markerSize=8, thickness=1)
        cv2.drawMarker(canvas, _to_int_point(x_nl_proj[idx], w, h), (180, 40, 180),
                       markerType=cv2.MARKER_CROSS, markerSize=9, thickness=1)

    cv2.putText(canvas, "Red: corrupted outliers", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 220), 2)
    cv2.putText(canvas, "Blue: inlier observations", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 120, 20), 2)
    cv2.putText(canvas, "Green X: RANSAC projection", (20, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 180, 40), 2)
    cv2.putText(canvas, "Magenta +: Nonlinear projection", (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 40, 180), 2)
    cv2.putText(canvas, "Synthetic PnP Overlay", (20, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    overlay_path = os.path.join(output_dir, "pnp_synthetic_overlay.png")
    cv2.imwrite(overlay_path, canvas)

    lin_err = np.linalg.norm(x_lin_proj - viz["x_noisy"], axis=1)
    ransac_err = np.linalg.norm(x_ransac_proj[inlier_idx] - x_corrupt[inlier_idx], axis=1)
    nl_err = np.linalg.norm(x_nl_proj[inlier_idx] - x_corrupt[inlier_idx], axis=1)

    hist_path = os.path.join(output_dir, "pnp_synthetic_error_hist.png")
    _save_hist_image(
        [
            ("LinearPnP", lin_err, (230, 180, 90)),
            ("PnPRANSAC", ransac_err, (90, 200, 90)),
            ("NonlinearPnP", nl_err, (200, 90, 200)),
        ],
        hist_path,
        bins=28,
    )

    return overlay_path, hist_path


def run_test(seed=7, n_points=120, outlier_ratio=0.2, noise_std=1.0):
    rng = np.random.default_rng(seed)

    K = np.array(
        [
            [568.996140852, 0.0, 643.21055941],
            [0.0, 568.988362396, 477.982801038],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    X_world = np.column_stack(
        (
            rng.uniform(-2.0, 2.0, n_points),
            rng.uniform(-1.5, 1.5, n_points),
            rng.uniform(4.0, 10.0, n_points),
        )
    )

    axis = rng.normal(size=3)
    angle = rng.uniform(-0.2, 0.2)
    R_gt = _axis_angle_to_rot(axis, angle)
    C_gt = rng.uniform(-0.3, 0.3, size=3).reshape(3, 1)

    x_clean = _project_points(X_world, C_gt, R_gt, K)
    x_noisy = x_clean + rng.normal(0.0, noise_std, x_clean.shape)

    # Inject outliers by replacing some 2D observations with random image locations.
    n_outliers = int(outlier_ratio * n_points)
    outlier_idx = rng.choice(n_points, size=n_outliers, replace=False)
    x_corrupt = x_noisy.copy()
    x_corrupt[outlier_idx, 0] = rng.uniform(0.0, 1280.0, n_outliers)
    x_corrupt[outlier_idx, 1] = rng.uniform(0.0, 960.0, n_outliers)

    C_lin, R_lin = LinearPnP(X_world, x_noisy, K)
    C_ransac, R_ransac, inliers = PnPRANSAC(
        X_world,
        x_corrupt,
        K,
        iterations=3000,
        threshold=4.0,
        sample_size=6,
        random_state=seed,
        return_inliers=True,
    )
    C_nl, R_nl = NonlinearPnP(X_world[inliers], x_corrupt[inliers], K, C_ransac, R_ransac)
    x_lin_proj = _project_points(X_world, C_lin, R_lin, K)
    x_ransac_proj = _project_points(X_world, C_ransac, R_ransac, K)
    x_nl_proj = _project_points(X_world, C_nl, R_nl, K)

    metrics = {
        "linear_rmse_px": _reprojection_rmse(X_world, x_noisy, C_lin, R_lin, K),
        "ransac_rmse_px": _reprojection_rmse(X_world[inliers], x_corrupt[inliers], C_ransac, R_ransac, K),
        "nonlinear_rmse_px": _reprojection_rmse(X_world[inliers], x_corrupt[inliers], C_nl, R_nl, K),
        "linear_center_err": float(np.linalg.norm(C_lin.reshape(3) - C_gt.reshape(3))),
        "ransac_center_err": float(np.linalg.norm(C_ransac.reshape(3) - C_gt.reshape(3))),
        "nonlinear_center_err": float(np.linalg.norm(C_nl.reshape(3) - C_gt.reshape(3))),
        "linear_rot_err_deg": _rotation_error_deg(R_lin, R_gt),
        "ransac_rot_err_deg": _rotation_error_deg(R_ransac, R_gt),
        "nonlinear_rot_err_deg": _rotation_error_deg(R_nl, R_gt),
        "inlier_count": int(np.sum(inliers)),
        "total_points": int(n_points),
    }

    viz_data = {
        "x_noisy": x_noisy,
        "x_corrupt": x_corrupt,
        "inliers": inliers,
        "x_lin_proj": x_lin_proj,
        "x_ransac_proj": x_ransac_proj,
        "x_nl_proj": x_nl_proj,
    }

    return metrics, viz_data


def main():
    metrics, viz_data = run_test()
    print("=== PnP Pipeline Sanity Test ===")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

    # Basic pass criteria for sanity checks on synthetic data.
    if metrics["nonlinear_rmse_px"] > metrics["ransac_rmse_px"] + 1e-6:
        raise RuntimeError("NonlinearPnP did not improve reprojection RMSE over RANSAC initialization.")
    if metrics["inlier_count"] < 30:
        raise RuntimeError("Too few inliers found by PnPRANSAC on synthetic test.")

    output_dir = str(Path(__file__).resolve().parent / "Data" / "IntermediateOutputImages" / "tests")
    overlay_path, hist_path = _save_visualizations(viz_data, output_dir)
    print(f"Saved visualization: {overlay_path}")
    print(f"Saved visualization: {hist_path}")

    print("PASS: LinearPnP, PnPRANSAC, and NonlinearPnP are working on synthetic data.")


if __name__ == "__main__":
    main()
