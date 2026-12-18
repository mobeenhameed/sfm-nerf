import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from IO import draw_matches, read_matching, read_K, draw_reproj, plot_3d, plot_3d_comparison, plot_3d_overlay, plot_3d_ba_comparison
from EstimateFundementalMatrix import estimate_F
from GetInlierRANSAC import ransac
from EssentialMatrixFromFundamentalMatrix import estimate_E
from ExtractCameraPose import extract_camera_pose
from LinearTriangulation import triangulate
from DisambiguateCameraPose import disambiguate
from NonlinearTriangulation import refine
from PnPRANSAC import pnp_ransac
from NonlinearPnP import nonlinear_pnp
from BundleAdjustment import bundle_adjustment

PHASE1_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = Path(PHASE1_DIR) / "Data"
OUT_DIR = Path(PHASE1_DIR).parent
NUM_IMAGES = 5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def project(X3D, C, R, K):
    """Project (N,3) world points through camera (C, R, K) → (N,2) pixels."""
    C = np.asarray(C, dtype=np.float64).reshape(3, 1)
    X_h = np.hstack((X3D, np.ones((len(X3D), 1))))
    P = K @ R @ np.hstack((np.eye(3), -C))
    x_h = (P @ X_h.T).T
    z = x_h[:, 2:3]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)
    return x_h[:, :2] / z


def cheirality_ok(X, C, R):
    """Return True if 3-D point X is in front of camera (C, R)."""
    return float(R[2] @ (np.asarray(X) - np.asarray(C).ravel())) > 0


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def reprojection_rmse(points, centers, rotations, camera_indices, point_indices, measured, K):
    residuals = np.empty_like(measured)
    for i, (center, rotation) in enumerate(zip(centers, rotations)):
        visible = camera_indices == i
        residuals[visible] = project(points[point_indices[visible]], center, rotation, K) - measured[visible]
    return float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))


def main():
    parser = argparse.ArgumentParser(description="Reconstruct five calibrated views.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    data_dir, output_dir = args.data_dir, args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    stages = []
    reprojection_gate_px = 10.0

    # ── Load calibration ──────────────────────────────────────────────────
    K = read_K(os.path.join(data_dir, "calibration.txt")).astype(np.float64)
    print(f"K loaded:\n{K}")

    # ── Load all matching files ───────────────────────────────────────────
    # all_matches[i][j] = list of Match(src in img i, dst in img j), i < j
    all_matches = [[[] for _ in range(NUM_IMAGES)] for _ in range(NUM_IMAGES)]
    for i in range(NUM_IMAGES - 1):
        path = os.path.join(data_dir, f"matching{i + 1}.txt")
        if os.path.exists(path):
            all_matches[i] = read_matching(path, NUM_IMAGES)

    # ── State ─────────────────────────────────────────────────────────────
    # cam_poses[i] = (C (3,1), R (3,3))  –  None until registered
    cam_poses = [None] * NUM_IMAGES

    # X3D_list[k]  = (3,) world point
    X3D_list = []

    # feat_map[(src_img_idx, feat_id)] = world point index
    feat_map = {}

    # observations[world_idx][cam_idx] = (u, v) float64 2-D measurement
    observations = {}

    # ── STEP 1: Initialise with image pair (0, 1) ─────────────────────────
    print("\n=== Initialising with images 1 & 2 ===")
    cam_poses[0] = (np.zeros((3, 1)), np.eye(3))

    matches_01 = all_matches[0][1]
    print(f"  Raw matches: {len(matches_01)}")

    inliers_01 = ransac(matches_01, m=2000, e=0.1)
    print(f"  RANSAC inliers: {len(inliers_01)}")

    F_01 = estimate_F(inliers_01)
    E_01 = estimate_E(F_01, K)
    C_set, R_set = extract_camera_pose(E_01)

    image0 = cv2.imread(str(data_dir / "1.png"))
    image1 = cv2.imread(str(data_dir / "2.png"))
    if image0 is None or image1 is None:
        raise FileNotFoundError(f"Missing input images in {data_dir}")
    outliers = list(set(matches_01)-set(inliers_01))
    cv2.imwrite(str(output_dir / "matches.png"), draw_matches(image0, image1, matches_01))
    cv2.imwrite(str(output_dir / "ransac.png"), draw_matches(image0, image1, inliers_01, outliers=outliers))
    # Triangulate under each of the 4 candidate poses, pick by cheirality
    cand_pts = []
    for C_c, R_c in zip(C_set, R_set):
        pts, _, _ = triangulate(inliers_01, cam_poses[0], (C_c, R_c), K)
        cand_pts.append(pts)

    best = disambiguate(cand_pts, C_set, R_set)
    cam_poses[1] = (C_set[best], R_set[best])
    print(f"  Camera 2 centre: {cam_poses[1][0].ravel()}")
    print(f"  best_idx={best},  R2 rotation angle ≈ {np.degrees(np.arccos((np.trace(R_set[best])-1)/2)):.1f}°")

    # Refine triangulation
    X_lin, _, feat_ids_01 = triangulate(inliers_01, cam_poses[0], cam_poses[1], K)
    X_ref = refine(X_lin, cam_poses[0], cam_poses[1], inliers_01, K)

    # --- Save linear vs nonlinear triangulation comparisons for image pair 1-2
    X_lin_arr = np.array(X_lin, dtype=np.float64)
    X_ref_arr = np.array(X_ref, dtype=np.float64)
    plot_3d(X_lin_arr,
            filename=os.path.join(output_dir, "triangulation_linear_cam1_cam2.png"))
    plot_3d(X_ref_arr,
            filename=os.path.join(output_dir, "triangulation_nonlinear_cam1_cam2.png"))
    plot_3d_comparison(X_lin_arr, X_ref_arr,
                       filename=os.path.join(output_dir, "triangulation_lin_vs_nonlin_cam1_cam2.png"))
    plot_3d_overlay(X_lin_arr, X_ref_arr,
                    filename=os.path.join(output_dir, "triangulation_overlay_cam1_cam2.png"))
    print(f"Saved triangulation comparison images for cam1-cam2 ({len(X_lin_arr)} pts linear, {len(X_ref_arr)} pts nonlinear)")

    for k, (X, fid, m) in enumerate(zip(X_ref, feat_ids_01, inliers_01)):
        widx = len(X3D_list)
        X3D_list.append(np.asarray(X, dtype=np.float64))
        feat_map[(0, fid)] = widx
        observations[widx] = {
            0: np.asarray(m.src_point, dtype=np.float64),
            1: np.asarray(m.dst_point, dtype=np.float64),
        }

    print(f"  World points after init: {len(X3D_list)}")

    # ── STEP 2: Incrementally register images 2 … NUM_IMAGES-1 ───────────
    for i in range(2, NUM_IMAGES):
        print(f"\n=== Registering image {i + 1} ===")

        # --- 2a. Collect 2D-3D correspondences via already-triangulated points
        X_pnp, x_pnp = [], []
        for j in range(i):
            for m in all_matches[j][i]:
                key = (j, m.id)
                if key in feat_map:
                    X_pnp.append(X3D_list[feat_map[key]])
                    x_pnp.append(np.asarray(m.dst_point, dtype=np.float64))

        print(f"  2D-3D correspondences for PnP: {len(X_pnp)}")
        if len(X_pnp) < 6:
            print(f"  Skipping image {i + 1}: not enough correspondences.")
            continue

        X_pnp = np.array(X_pnp)
        x_pnp = np.array(x_pnp)

        # --- 2b. PnP RANSAC + nonlinear refinement
        try:
            C_r, R_r, inliers = pnp_ransac(
                X_pnp, x_pnp, K, iterations=5000, threshold=reprojection_gate_px,
                sample_size=6, random_state=args.seed, return_inliers=True,
            )
        except RuntimeError as error:
            print(f"  Skipping image {i + 1}: {error}")
            continue
        C_opt, R_opt = nonlinear_pnp(X_pnp[inliers], x_pnp[inliers], K, C_r, R_r)
        cam_poses[i] = (C_opt, R_opt)
        print(f"  Camera {i + 1} centre: {C_opt.ravel()}")

        # --- 2c. Register 2D observations of existing world points for camera i
        for j in range(i):
            for m in all_matches[j][i]:
                key = (j, m.id)
                if key in feat_map:
                    widx = feat_map[key]
                    if widx not in observations:
                        observations[widx] = {}
                    point = X3D_list[widx]
                    measured = np.asarray(m.dst_point, dtype=np.float64)
                    if i not in observations[widx] and cheirality_ok(point, C_opt, R_opt):
                        error = np.linalg.norm(project(np.asarray([point]), C_opt, R_opt, K)[0] - measured)
                        if error <= reprojection_gate_px:
                            observations[widx][i] = measured

        # --- 2d. Triangulate new 3D points visible from camera i + any earlier camera
        new_pts = 0
        for j in range(i):
            if cam_poses[j] is None:
                continue
            for m in all_matches[j][i]:
                key = (j, m.id)
                if key in feat_map:
                    continue
                try:
                    X_lin_new, _, _ = triangulate([m], cam_poses[j], cam_poses[i], K)
                    X_ref_new = refine(X_lin_new, cam_poses[j], cam_poses[i], [m], K)
                    Xn = np.asarray(X_ref_new[0], dtype=np.float64)

                    # Cheirality guard
                    Cj, Rj = cam_poses[j]
                    Ci, Ri = cam_poses[i]
                    if not cheirality_ok(Xn, Cj, Rj) or not cheirality_ok(Xn, Ci, Ri):
                        continue

                    source_error = np.linalg.norm(project(Xn[None], Cj, Rj, K)[0] - m.src_point)
                    destination_error = np.linalg.norm(project(Xn[None], Ci, Ri, K)[0] - m.dst_point)
                    if max(source_error, destination_error) > reprojection_gate_px:
                        continue

                    widx = len(X3D_list)
                    X3D_list.append(Xn)
                    feat_map[key] = widx
                    observations[widx] = {
                        j: np.asarray(m.src_point, dtype=np.float64),
                        i: np.asarray(m.dst_point, dtype=np.float64),
                    }
                    new_pts += 1
                except Exception:
                    continue

        print(f"  New points: {new_pts}  |  Total: {len(X3D_list)}")

        # --- 2e. Bundle Adjustment over all registered cameras so far
        print(f"  Running Bundle Adjustment (cameras 1..{i + 1}) …")
        registered = [k for k in range(i + 1) if cam_poses[k] is not None]
        cam_remap  = {orig: new for new, orig in enumerate(registered)}

        ba_cam_idx, ba_pt_idx, ba_pts_2d = [], [], []
        X3D_arr = np.array(X3D_list, dtype=np.float64)
        X3D_before_ba = X3D_arr.copy()

        for widx, obs in observations.items():
            for cam_orig, pt2d in obs.items():
                if cam_orig not in cam_remap:
                    continue
                ba_cam_idx.append(cam_remap[cam_orig])
                ba_pt_idx.append(widx)
                ba_pts_2d.append(pt2d)

        ba_C = [cam_poses[k][0] for k in registered]
        ba_R = [cam_poses[k][1] for k in registered]

        camera_indices = np.asarray(ba_cam_idx, dtype=np.int32)
        point_indices = np.asarray(ba_pt_idx, dtype=np.int32)
        measured = np.asarray(ba_pts_2d, dtype=np.float64)
        before = reprojection_rmse(X3D_arr, ba_C, ba_R, camera_indices, point_indices, measured, K)
        try:
            C_opt_list, R_opt_list, X_opt = bundle_adjustment(
                ba_C, ba_R, X3D_arr,
                camera_indices,
                point_indices,
                measured,
                K,
                fixed_camera_indices=[0],
                max_nfev=200,
                verbose=0,
            )
            after = reprojection_rmse(X_opt, C_opt_list, R_opt_list, camera_indices, point_indices, measured, K)
            stages.append({
                "views": len(registered), "points": len(X3D_arr), "observations": len(measured),
                "before_rmse_px": before, "after_rmse_px": after,
            })
            print(f"  Reprojection RMSE: {before:.3f} → {after:.3f} px ({len(measured)} observations)")
            for new_idx, orig_idx in enumerate(registered):
                cam_poses[orig_idx] = (C_opt_list[new_idx], R_opt_list[new_idx])
            for k in range(len(X3D_list)):
                X3D_list[k] = X_opt[k]
            X3D_after_ba = np.array(X3D_list, dtype=np.float64)
            plot_3d_ba_comparison(
                X3D_before_ba, X3D_after_ba, cam_poses,
                filename=os.path.join(output_dir, f"reconstruction_ba_cam{i + 1}.png"),
            )
            print(f"  Bundle Adjustment complete. Saved reconstruction_ba_cam{i + 1}.png")
        except Exception as e:
            print(f"  Bundle Adjustment failed ({e}); keeping current estimates.")

    # ── OUTPUT ──────────────────────────────────────────────────────────────
    print("\n=== Saving outputs ===")
    X3D_arr = np.array(X3D_list, dtype=np.float64)

    # Top-view scatter (X vs Z) – full reconstruction after bundle adjustment
    plot_3d(X3D_arr, filename=os.path.join(output_dir, "reconstruction_final.png"))
    print(f"Saved reconstruction_final.png  ({len(X3D_arr)} points)")

    # Per-camera reprojection visualisations
    for i, pose in enumerate(cam_poses):
        if pose is None:
            continue
        C, R = pose
        reproj_all = project(X3D_arr, C, R, K)

        gt_pts, rp_pts = [], []
        for widx, obs in observations.items():
            if i in obs:
                gt_pts.append(np.array(obs[i], dtype=np.float32))
                rp_pts.append(reproj_all[widx].astype(np.float32))

        if not gt_pts:
            continue

        img_path = os.path.join(data_dir, f"{i + 1}.png")
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((600, 800, 3), dtype=np.uint8)

        out = draw_reproj(img.copy(), gt_pts, rp_pts)
        out_path = os.path.join(output_dir, f"reprojection_cam{i + 1}.png")
        cv2.imwrite(out_path, out)
        print(f"Saved reprojection_cam{i + 1}.png  ({len(gt_pts)} points)")

    registered = [(i + 1, pose) for i, pose in enumerate(cam_poses) if pose is not None]
    np.savez_compressed(
        output_dir / "reconstruction.npz", points=X3D_arr,
        camera_ids=np.array([i for i, _ in registered]),
        camera_centers=np.array([np.asarray(pose[0]).ravel() for _, pose in registered]),
    )
    metrics = {"seed": args.seed, "reprojection_gate_px": reprojection_gate_px, "registered_views": len(registered), "points": len(X3D_arr), "bundle_adjustment": stages}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\nDone.")


if __name__ == "__main__":
    main()
