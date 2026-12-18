from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import imageio.v3 as iio
except ImportError:
    iio = None


def _to_float_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)

    if image.shape[2] == 4:
        rgb = image[..., :3].astype(np.float32)
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        # Composite RGBA over white background for stable comparisons.
        image = rgb * alpha + 255.0 * (1.0 - alpha)
    else:
        image = image[..., :3].astype(np.float32)

    return image / 255.0


def _read_image(path: Path) -> np.ndarray:
    if iio is not None:
        return np.asarray(iio.imread(path))

    try:
        from PIL import Image

        return np.asarray(Image.open(path))
    except ImportError:
        pass

    try:
        import matplotlib.pyplot as plt

        img = np.asarray(plt.imread(path))
        if img.dtype.kind == "f":
            img = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
        return img
    except ImportError as exc:
        raise ImportError(
            "No image reader available. Install one of: imageio, Pillow, or matplotlib."
        ) from exc


def psnr(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= eps:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(window_size, dtype=np.float32) - window_size // 2
    gauss_1d = np.exp(-(coords**2) / (2.0 * sigma**2))
    gauss_1d = gauss_1d / np.sum(gauss_1d)
    kernel_2d = np.outer(gauss_1d, gauss_1d)
    return kernel_2d.astype(np.float32)


def _filter2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    k = kernel.shape[0]
    pad = k // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(0, 1))
    return np.einsum("hwckl,kl->hwc", windows, kernel, optimize=True)


def ssim(pred: np.ndarray, target: np.ndarray, window_size: int = 11, sigma: float = 1.5) -> float:
    kernel = _gaussian_window(window_size=window_size, sigma=sigma)

    mu_x = _filter2d(pred, kernel)
    mu_y = _filter2d(target, kernel)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = _filter2d(pred * pred, kernel) - mu_x_sq
    sigma_y_sq = _filter2d(target * target, kernel) - mu_y_sq
    sigma_xy = _filter2d(pred * target, kernel) - mu_xy

    sigma_x_sq = np.maximum(sigma_x_sq, 0.0)
    sigma_y_sq = np.maximum(sigma_y_sq, 0.0)

    c1 = (0.01 * 1.0) ** 2
    c2 = (0.03 * 1.0) ** 2

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def _infer_gt_from_render_name(
    rendered_image: Path,
    dataset_dir: Path,
    transforms_path: Path,
) -> Path:
    match = re.search(r"(\d+)", rendered_image.stem)
    if match is None:
        raise ValueError(
            f"Could not extract frame index from rendered filename: {rendered_image.name}. "
            "Expected something like render_000.png."
        )
    index = int(match.group(1))

    with transforms_path.open("r", encoding="utf-8") as f:
        transforms = json.load(f)
    frames = transforms.get("frames", [])

    if index < 0 or index >= len(frames):
        raise IndexError(
            f"Frame index {index} is out of range for {transforms_path} (frames={len(frames)})."
        )

    rel = frames[index]["file_path"].lstrip("./\\")
    return dataset_dir / f"{rel}.png"


def _extract_index(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    if match is None:
        raise ValueError(
            f"Could not extract frame index from filename: {path.name}. "
            "Expected something like render_000.png."
        )
    return int(match.group(1))


def _iter_images(folder: Path) -> Iterable[Path]:
    exts = ("*.png", "*.jpg", "*.jpeg")
    files: list[Path] = []
    for ext in exts:
        files.extend(folder.glob(ext))
    return sorted(files)


def _resolve_gt_for_pred(
    pred_image: Path,
    gt_path: Path | None,
    dataset_dir: Path,
    transforms_path: Path,
) -> Path:
    if gt_path is None:
        return _infer_gt_from_render_name(pred_image, dataset_dir, transforms_path)

    if gt_path.is_file():
        return gt_path

    direct = gt_path / pred_image.name
    if direct.exists():
        return direct

    return _infer_gt_from_render_name(pred_image, dataset_dir, transforms_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute PSNR and SSIM between rendered and GT images (single image or folder)."
    )
    parser.add_argument(
        "--pred",
        type=Path,
        default=Path("Phase2/rendered_output_new/lego/lego"),
        help="Path to rendered image OR folder of rendered images.",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=None,
        help="Path to GT image OR GT folder. If omitted, inferred using transforms file and render index.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("Phase2/Data/lego"),
        help="Dataset root used when inferring GT path.",
    )
    parser.add_argument(
        "--transforms",
        type=Path,
        default=Path("Phase2/Data/lego/transforms_test.json"),
        help="Transforms JSON used when inferring GT path.",
    )
    parser.add_argument(
        "--print-each",
        action="store_true",
        help="Print per-image PSNR/SSIM when evaluating a folder.",
    )
    args = parser.parse_args()

    pred_path = args.pred
    gt_path = args.gt

    if not pred_path.exists():
        raise FileNotFoundError(f"Pred path not found: {pred_path}")
    if gt_path is not None and not gt_path.exists():
        raise FileNotFoundError(f"GT path not found: {gt_path}")

    if pred_path.is_file():
        gt_file = _resolve_gt_for_pred(pred_path, gt_path, args.dataset_dir, args.transforms)
        if not gt_file.exists():
            raise FileNotFoundError(f"Ground-truth image not found: {gt_file}")

        pred_img = _to_float_rgb(_read_image(pred_path))
        gt_img = _to_float_rgb(_read_image(gt_file))

        if pred_img.shape != gt_img.shape:
            raise ValueError(
                f"Image shape mismatch: pred={pred_img.shape}, gt={gt_img.shape}. "
                "Please compare images with the same resolution."
            )

        psnr_value = psnr(pred_img, gt_img)
        ssim_value = ssim(pred_img, gt_img)
        print(f"Pred: {pred_path}")
        print(f"GT  : {gt_file}")
        print(f"PSNR: {psnr_value:.4f} dB")
        print(f"SSIM: {ssim_value:.6f}")
        return

    pred_images = list(_iter_images(pred_path))
    if not pred_images:
        raise ValueError(f"No images found in folder: {pred_path}")
    pred_images.sort(key=_extract_index)

    psnr_values: list[float] = []
    ssim_values: list[float] = []

    print(f"Pred folder: {pred_path}")
    print(f"GT source  : {gt_path if gt_path is not None else '(inferred via transforms)'}")
    print(f"Num images : {len(pred_images)}")

    for pred_img_path in pred_images:
        gt_img_path = _resolve_gt_for_pred(pred_img_path, gt_path, args.dataset_dir, args.transforms)
        if not gt_img_path.exists():
            raise FileNotFoundError(f"Ground-truth image not found for {pred_img_path.name}: {gt_img_path}")

        pred_img = _to_float_rgb(_read_image(pred_img_path))
        gt_img = _to_float_rgb(_read_image(gt_img_path))
        if pred_img.shape != gt_img.shape:
            raise ValueError(
                f"Image shape mismatch for {pred_img_path.name}: pred={pred_img.shape}, gt={gt_img.shape}"
            )

        cur_psnr = psnr(pred_img, gt_img)
        cur_ssim = ssim(pred_img, gt_img)
        psnr_values.append(cur_psnr)
        ssim_values.append(cur_ssim)

        if args.print_each:
            print(f"{pred_img_path.name}: PSNR={cur_psnr:.4f} dB, SSIM={cur_ssim:.6f}")

    mean_psnr = float(np.mean(psnr_values))
    mean_ssim = float(np.mean(ssim_values))

    print("\nAverages:")
    print(f"PSNR: {mean_psnr:.4f} dB")
    print(f"SSIM: {mean_ssim:.6f}")


if __name__ == "__main__":
    main()
