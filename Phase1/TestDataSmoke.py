import glob
import os
from pathlib import Path
import re
import numpy as np
import cv2

from IO import read_matching, read_K
from GetInlierRANSAC import ransac
from EstimateFundementalMatrix import estimate_F
from EssentialMatrixFromFundamentalMatrix import estimate_E
from ExtractCameraPose import extract_camera_pose


def _matching_file_key(path):
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"matching(\d+)", name)
    return int(m.group(1)) if m else 10**9


def _epipolar_errors(F, matches):
    errs = []
    for match in matches:
        x1 = np.array([match.src_point[0], match.src_point[1], 1.0], dtype=np.float64)
        x2 = np.array([match.dst_point[0], match.dst_point[1], 1.0], dtype=np.float64)
        errs.append(abs(x2.T @ F @ x1))
    return np.asarray(errs, dtype=np.float64)


def _save_correspondence_visual(pair_matches, best_inliers, output_path, max_draw=250):
    inlier_ids = {id(m) for m in best_inliers}
    inlier_matches = [m for m in pair_matches if id(m) in inlier_ids]
    outlier_matches = [m for m in pair_matches if id(m) not in inlier_ids]

    if len(inlier_matches) > max_draw:
        idx = np.linspace(0, len(inlier_matches) - 1, max_draw, dtype=int)
        inlier_matches = [inlier_matches[i] for i in idx]
    if len(outlier_matches) > max_draw:
        idx = np.linspace(0, len(outlier_matches) - 1, max_draw, dtype=int)
        outlier_matches = [outlier_matches[i] for i in idx]

    h, w_single = 960, 1280
    gap = 40
    canvas = np.full((h, 2 * w_single + gap, 3), 255, dtype=np.uint8)
    xshift = w_single + gap

    def draw_match(match, color, alpha=0.35):
        x1, y1 = int(match.src_point[0]), int(match.src_point[1])
        x2, y2 = int(match.dst_point[0] + xshift), int(match.dst_point[1])
        overlay = canvas.copy()
        cv2.line(overlay, (x1, y1), (x2, y2), color, 1)
        cv2.circle(overlay, (x1, y1), 2, color, -1)
        cv2.circle(overlay, (x2, y2), 2, color, -1)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

    for match in outlier_matches:
        draw_match(match, (40, 40, 220), alpha=0.25)
    for match in inlier_matches:
        draw_match(match, (40, 170, 40), alpha=0.35)

    cv2.line(canvas, (w_single + gap // 2, 0), (w_single + gap // 2, h - 1), (180, 180, 180), 1)
    cv2.putText(canvas, "Image 1", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.putText(canvas, "Image 2", (xshift + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.putText(canvas, "Green: inliers", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 170, 40), 2)
    cv2.putText(canvas, "Red: outliers", (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 220), 2)
    cv2.putText(canvas, "Pair (1,2) correspondence visualization", (20, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
    cv2.imwrite(output_path, canvas)


def _save_error_hist(all_err, inlier_err, output_path):
    width, height = 1100, 700
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    margin_left, margin_right, margin_top, margin_bottom = 70, 30, 40, 60
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    cv2.rectangle(img, (margin_left, margin_top), (margin_left + plot_w, margin_top + plot_h), (230, 230, 230), 1)

    bins = 35
    hist_all, edges = np.histogram(all_err, bins=bins)
    hist_in, _ = np.histogram(inlier_err, bins=edges)
    max_x = max(1e-8, float(edges[-1]))
    max_y = max(1, int(max(np.max(hist_all), np.max(hist_in))))

    for i in range(len(hist_all)):
        x0 = margin_left + int((edges[i] / max_x) * plot_w)
        x1 = margin_left + int((edges[i + 1] / max_x) * plot_w)
        yb = margin_top + plot_h
        y_all = yb - int((hist_all[i] / max_y) * plot_h)
        y_in = yb - int((hist_in[i] / max_y) * plot_h)
        cv2.rectangle(img, (x0, y_all), (max(x0 + 1, x1), yb), (220, 170, 80), -1)
        cv2.rectangle(img, (x0, y_in), (max(x0 + 1, x1), yb), (80, 180, 80), -1)

    cv2.putText(img, "All matches", (margin_left + 10, margin_top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 170, 80), 2)
    cv2.putText(img, "RANSAC inliers", (margin_left + 10, margin_top + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 180, 80), 2)
    cv2.putText(img, "Epipolar Error Histogram", (margin_left, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.putText(img, "|x2^T F x1|", (margin_left + plot_w // 2 - 70, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    cv2.putText(img, "Count", (10, margin_top + plot_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    cv2.imwrite(output_path, img)


def main():
    np.random.seed(7)
    data_dir = os.path.join("Phase1", "Data")
    calibration_path = os.path.join(data_dir, "calibration.txt")
    matching_paths = sorted(glob.glob(os.path.join(data_dir, "matching*.txt")), key=_matching_file_key)

    if not os.path.exists(calibration_path):
        raise FileNotFoundError(f"Missing calibration file: {calibration_path}")
    if len(matching_paths) == 0:
        raise FileNotFoundError(f"No matching files found in: {data_dir}")

    num_images = len(matching_paths) + 1
    K = read_K(calibration_path).astype(np.float64)

    all_matches = [[[] for _ in range(num_images)] for _ in range(num_images)]
    for i, path in enumerate(matching_paths):
        all_matches[i] = read_matching(path, num_images)

    # Use first image pair (1, 2), i.e., indices (0, 1) for smoke checks.
    pair_matches = all_matches[0][1]
    if len(pair_matches) < 8:
        raise RuntimeError("Insufficient correspondences in pair (1,2) for F estimation.")

    np.random.seed(7)
    best_inliers = []
    best_threshold = None
    for threshold in [0.05, 0.1, 0.2, 0.5, 1.0]:
        inliers = ransac(pair_matches, m=2000, e=threshold)
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_threshold = threshold

    if len(best_inliers) < 20:
        raise RuntimeError(
            f"RANSAC produced too few inliers ({len(best_inliers)}). "
            "Check matching data or RANSAC parameters."
        )

    F = estimate_F(best_inliers)
    E = estimate_E(F, K)
    C_set, R_set = extract_camera_pose(E)

    inlier_err = _epipolar_errors(F, best_inliers)
    all_err = _epipolar_errors(F, pair_matches)

    _, sE, _ = np.linalg.svd(E)
    ortho_errs = [np.linalg.norm(R.T @ R - np.eye(3), ord="fro") for R in R_set]
    dets = [np.linalg.det(R) for R in R_set]

    print("=== Real-Data Geometry Smoke Test ===")
    print(f"num_images: {num_images}")
    print(f"pair_1_2_total_matches: {len(pair_matches)}")
    print(f"pair_1_2_inliers: {len(best_inliers)} (threshold={best_threshold})")
    print(f"epipolar_error_mean_all: {np.mean(all_err):.6f}")
    print(f"epipolar_error_mean_inliers: {np.mean(inlier_err):.6f}")
    print(f"epipolar_error_median_inliers: {np.median(inlier_err):.6f}")
    print(f"E_singular_values: {sE}")
    print(f"num_pose_candidates: {len(C_set)}")
    print(f"R_det_range: [{min(dets):.6f}, {max(dets):.6f}]")
    print(f"R_orthogonality_fro_max: {max(ortho_errs):.6e}")

    if len(C_set) != 4 or len(R_set) != 4:
        raise RuntimeError("Camera pose extraction did not return 4 candidates.")
    if min(dets) < 0.99 or max(dets) > 1.01:
        raise RuntimeError("Extracted rotation determinant out of expected range near +1.")
    if max(ortho_errs) > 1e-2:
        raise RuntimeError("Extracted rotation matrices are not sufficiently orthonormal.")

    output_dir = str(Path(__file__).resolve().parent / "Data" / "IntermediateOutputImages" / "tests")
    os.makedirs(output_dir, exist_ok=True)
    corr_path = os.path.join(output_dir, "realdata_pair12_inlier_outlier_matches.png")
    hist_path = os.path.join(output_dir, "realdata_pair12_epipolar_error_hist.png")
    _save_correspondence_visual(pair_matches, best_inliers, corr_path)
    _save_error_hist(all_err, inlier_err, hist_path)
    print(f"Saved visualization: {corr_path}")
    print(f"Saved visualization: {hist_path}")

    print("PASS: IO, RANSAC-F, E estimation, and pose extraction are consistent on real data.")


if __name__ == "__main__":
    main()
