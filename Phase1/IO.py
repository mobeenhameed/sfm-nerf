import cv2
import numpy as np
import matplotlib.pyplot as plt


class Match:
    def __init__(self, src_point, dst_point, id):
        self.src_point = src_point
        self.dst_point= dst_point
        self.id = id

    def __repr__(self):
        return f'(ID {self.id}: {self.src_point[0]:.3f}, {self.src_point[1]:.3f})-->({self.dst_point[0]:.3f}, {self.dst_point[1]:.3f})'

def read_matching(matchfile, num_images):
    matches = [[] for _ in range(num_images)]
    with open(matchfile) as f:
        lines = f.readlines()
        nfeatures = int(lines[0][11:])
        id = 0
        for l in lines[1:]:
            fields = l.split(' ')
            nmatches = np.int32(fields[0])-1
            src_point = np.float32((fields[4], fields[5]))
            i = 0
            while i < 3*nmatches:
                dst = np.int32(fields[6+i])-1
                dst_point = np.float32((fields[7+i], fields[8+i]))
                m = Match(src_point, dst_point, id)
                matches[dst].append(m)
                i += 3
            id += 1
    return matches

def read_K(calibration_file):
    K = []
    with open(calibration_file) as f:
        for l in f.readlines():
            K.append(l.split(' '))

    return np.float32(K)


def draw_matches_internal(out, pts, xshift, color):
        for p in pts:
            (x1, y1), (x2, y2) = np.int32((p.src_point, p.dst_point))
            x2_shifted = x2 + xshift

            cv2.circle(out, (x1, y1), 4, (0,0,255), -1)
            cv2.circle(out, (x2_shifted, y2), 4, (0,0,255), -1)
            cv2.line(out, (x1, y1), (x2_shifted, y2), color, 1)
        return out

def draw_matches(img1, img2, pts, outliers=None, color=(0,255,0), outlier_color=(0, 0, 255)):
    h = max(img1.shape[0], img2.shape[0])
    w = img1.shape[1] + img2.shape[1]
    out = np.zeros((h, w, 3), dtype=np.uint8)

    out[:img1.shape[0], :img1.shape[1]] = img1
    out[:img2.shape[0], img1.shape[1]:] = img2
    
    out = draw_matches_internal(out, pts, img1.shape[1], color)

    if outliers:
        out = draw_matches_internal(out, outliers, img1.shape[1], outlier_color)

    return out

def plot_3d(pts, filename='proj.png'):
    import os as _os
    plt.figure(figsize=(7, 7))
    plt.xlabel('X')
    plt.ylabel('Z')
    plt.axis('equal')
    plt.title(_os.path.splitext(_os.path.basename(filename))[0].replace('_', ' '))

    # for p, c in zip(pts, colors):
        # x = p[:, 0]
        # z = p[:, 2]

        # plt.scatter(x, z, color=c, s=1)
    x = pts[:, 0]
    z = pts[:, 2]

    plt.scatter(x, z, s=1)

    plt.savefig(filename)
    # plt.show()

def plot_3d_comparison(pts_lin, pts_nonlin, filename='triangulation_lin_vs_nonlin.png'):
    """Overlay linear (blue) and nonlinear (orange) triangulated points in the X-Z plane."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, pts, label, color in [
        (axes[0], pts_lin,    'Linear',    'steelblue'),
        (axes[1], pts_nonlin, 'Nonlinear', 'darkorange'),
    ]:
        ax.scatter(pts[:, 0], pts[:, 2], s=1, color=color)
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
        ax.set_title(f'Triangulation – {label}  ({len(pts)} pts)')
        ax.set_aspect('equal')
        ax.grid(True, linewidth=0.4)

    plt.suptitle('Linear vs Non-linear Triangulation (X-Z top view)', fontsize=13)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)


def plot_3d_overlay(pts_lin, pts_nonlin, filename='triangulation_overlay.png'):
    """Single plot overlaying linear and nonlinear points with a legend."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(pts_lin[:, 0],    pts_lin[:, 2],    s=1, color='steelblue',  alpha=0.6, label=f'Linear ({len(pts_lin)} pts)')
    ax.scatter(pts_nonlin[:, 0], pts_nonlin[:, 2], s=1, color='darkorange', alpha=0.6, label=f'Nonlinear ({len(pts_nonlin)} pts)')
    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_title('Linear vs Non-linear Triangulation (X-Z top view)')
    ax.set_aspect('equal')
    ax.grid(True, linewidth=0.4)
    ax.legend(markerscale=6, fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)


def plot_3d_all(pts, filename='proj_all.png'):
    import os as _os
    colors = ['red', 'green', 'blue', 'magenta']
    plt.figure(figsize=(7, 7))
    plt.xlabel('X')
    plt.ylabel('Z')
    plt.axis('equal')
    plt.title(_os.path.splitext(_os.path.basename(filename))[0].replace('_', ' '))

    for p, c in zip(pts, colors):
        x = p[:, 0]
        z = p[:, 2]

        plt.scatter(x, z, color=c, s=1)
    plt.savefig(filename)
    # plt.show()

def plot_3d_ba_comparison(pts_before, pts_after, cam_poses, filename='reconstruction_ba_comparison.png'):
    """
    Overlay 3D points before (blue) and after (red) bundle adjustment in the X-Z plane,
    with registered camera centres drawn as numbered triangle markers.

    Args:
        pts_before : (N, 3) array of world points before BA.
        pts_after  : (N, 3) array of world points after BA.
        cam_poses  : list of (C (3,1), R (3,3)) or None, one entry per image index.
        filename   : output path.
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(pts_before[:, 0], pts_before[:, 2], s=1, color='blue',
               alpha=0.5, label='before bund adj')
    ax.scatter(pts_after[:, 0],  pts_after[:, 2],  s=1, color='red',
               alpha=0.5, label='after bund adj')

    markers = ['v', '^', '<', '>', 'D']
    colors_cam = ['darkgreen', 'olive', 'purple', 'saddlebrown', 'teal']
    for idx, pose in enumerate(cam_poses):
        if pose is None:
            continue
        C = np.asarray(pose[0], dtype=np.float64).ravel()
        marker = markers[idx % len(markers)]
        color  = colors_cam[idx % len(colors_cam)]
        ax.scatter(C[0], C[2], s=120, marker=marker, color=color, zorder=5)
        ax.text(C[0], C[2] + 0.3, str(idx + 1), fontsize=9, ha='center',
                color=color, fontweight='bold')

    ax.set_xlabel('x')
    ax.set_ylabel('z')
    ax.set_title('Reconstruction – before vs after Bundle Adjustment')
    ax.legend(markerscale=6, fontsize=10)
    ax.grid(True, linewidth=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)


def draw_reproj(out, pts, reproj):
    for p, r in zip(pts, reproj):
        p = np.int32(p)
        r = np.int32(r)
        cv2.circle(out, p, 2, (0, 255 ,0), -1)
        cv2.circle(out, r, 2, (0,0,255), -1)
    return out