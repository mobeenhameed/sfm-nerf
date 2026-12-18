from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def safe_name(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("_")


def split_tail(points: list[tuple[int, float]], warmup_fraction: float = 0.05) -> list[tuple[int, float]]:
    if not points:
        return []
    start_idx = max(1, int(len(points) * warmup_fraction))
    return points[start_idx:]


def positive_floor(values: list[float], floor: float = 1e-8) -> list[float]:
    return [max(v, floor) for v in values]


def y_limits_with_margin(values: list[float], margin_ratio: float = 0.08) -> tuple[float, float]:
    if not values:
        return (0.0, 1.0)
    vmin = min(values)
    vmax = max(values)
    if vmax <= vmin:
        span = max(abs(vmax), 1.0) * margin_ratio
        return (vmin - span, vmax + span)
    span = vmax - vmin
    return (vmin - span * margin_ratio, vmax + span * margin_ratio)


def collect_scalars(logdir: Path) -> dict[str, list[tuple[int, float]]]:
    events_files = sorted(logdir.rglob("events.out.tfevents.*"))
    by_tag: dict[str, dict[int, tuple[float, float]]] = {}

    for event_file in events_files:
        acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        try:
            acc.Reload()
        except Exception:
            continue

        scalar_tags = acc.Tags().get("scalars", [])
        for tag in scalar_tags:
            latest_for_step = by_tag.setdefault(tag, {})
            for item in acc.Scalars(tag):
                previous = latest_for_step.get(item.step)
                # Keep the most recent value for duplicate steps.
                if previous is None or item.wall_time >= previous[0]:
                    latest_for_step[item.step] = (item.wall_time, float(item.value))

    merged: dict[str, list[tuple[int, float]]] = {}
    for tag, step_map in by_tag.items():
        merged[tag] = sorted((step, value) for step, (_, value) in step_map.items())

    return merged


def plot_tag(tag: str, points: list[tuple[int, float]], output_dir: Path) -> Path:
    steps = [p[0] for p in points]
    values = [p[1] for p in points]
    safe_values = positive_floor(values)
    tail_points = split_tail(points)
    tail_steps = [p[0] for p in tail_points]
    tail_values = [p[1] for p in tail_points]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(steps, safe_values, linewidth=1.7)
    axes[0].set_yscale("log")
    axes[0].set_title(f"{tag} (full, log scale)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Value")
    axes[0].grid(True, alpha=0.3)

    if tail_steps and tail_values:
        ylo, yhi = y_limits_with_margin(tail_values)
        axes[1].plot(tail_steps, tail_values, linewidth=1.7, color="tab:orange")
        axes[1].set_ylim(ylo, yhi)
    axes[1].set_title(f"{tag} (tail zoom, linear)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Value")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    out_path = output_dir / f"{safe_name(tag)}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_combined(all_points: dict[str, list[tuple[int, float]]], output_dir: Path) -> Path | None:
    if not all_points:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plotted_full = False
    plotted_tail = False

    for tag, points in sorted(all_points.items()):
        if not points:
            continue
        steps = [p[0] for p in points]
        values = [p[1] for p in points]
        safe_values = positive_floor(values)
        axes[0].plot(steps, safe_values, linewidth=1.5, label=tag)
        plotted_full = True

        tail_points = split_tail(points)
        if tail_points:
            tail_steps = [p[0] for p in tail_points]
            tail_values = [p[1] for p in tail_points]
            axes[1].plot(tail_steps, tail_values, linewidth=1.5, label=tag)
            plotted_tail = True

    if not plotted_full:
        plt.close(fig)
        return None

    axes[0].set_yscale("log")
    axes[0].set_title("TensorBoard Scalars (full, log scale)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Value")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("TensorBoard Scalars (tail zoom, linear)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Value")
    axes[1].grid(True, alpha=0.3)
    if plotted_tail:
        axes[1].legend()

    fig.tight_layout()

    out_path = output_dir / "all_scalars_combined.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TensorBoard scalar plots to PNG images.")
    parser.add_argument(
        "--logdir",
        type=Path,
        default=Path("logs"),
        help="Root directory containing TensorBoard event files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs") / "rendered_tensorboard",
        help="Directory where output PNG images will be saved.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_scalars = collect_scalars(args.logdir)

    if not all_scalars:
        print(f"No scalar tags found under: {args.logdir}")
        return

    created: list[Path] = []
    for tag, points in sorted(all_scalars.items()):
        if not points:
            continue
        created.append(plot_tag(tag, points, args.output_dir))

    combined = plot_combined(all_scalars, args.output_dir)
    if combined is not None:
        created.append(combined)

    print(f"Exported {len(created)} images to: {args.output_dir}")
    for path in created:
        print(path)


if __name__ == "__main__":
    main()
