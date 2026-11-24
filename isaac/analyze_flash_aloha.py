"""Evaluate the Flash ALOHA masks on paired LiteArm operator/clean renders.

For every state the mask is computed from that state's joints, projected through
the calibrated overhead and wrist cameras, and applied to both the operator and
the clean image.  The operator image is the training-time input; the clean image
is the deployment-time input.  Metrics therefore separate three things:

* how much of the operator the mask hides (operator coverage / residual);
* what the mask costs the task (object, gripper and plate pixels);
* how much of the paired train/deploy difference the mask removes.

A mask that hides the operator but also hides the target cannot align the
policy's inputs: both sets of pixels become zero, but the deployment image loses
information the training image never had either.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from occlusion_masking.flash_aloha import FlashAlohaMasker
from occlusion_masking.flash_aloha_eval import (
    HUMAN_CODES, load_frame, part_available, required_parts, score_mask,
)

STRATEGIES = (
    "end_effector", "end_effector_centered", "end_effector_tuned",
    "end_effector_literal", "end_effector_and_arm_cameras",
    "end_effector_tuned_and_arm_cameras", "arm_cameras", "moving_block",
    "prioproceptive", "none", "oracle",
)
POLICY_CAMERAS = ("flash_overhead", "flash_wrist")
ALL_CAMERAS = ("flash_overhead", "flash_wrist", "flash_wrist_forward", "front_high")
COLORS = {"end_effector": "#1f77b4", "end_effector_centered": "#4c9be8",
          "end_effector_tuned": "#0b6b3a", "end_effector_literal": "#d62728",
          "end_effector_and_arm_cameras": "#9467bd",
          "end_effector_tuned_and_arm_cameras": "#2ca02c",
          "arm_cameras": "#8c564b", "moving_block": "#e377c2",
          "prioproceptive": "#7f7f7f", "none": "#111111", "oracle": "#ff7f0e"}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [value for value in values if value is not None and not math.isnan(value)]
    return float(np.mean(values)) if values else None


def load_scenes(render: Path) -> list[dict]:
    scenes = []
    for folder in sorted(path for path in render.iterdir()
                         if (path / "manifest.json").is_file()):
        manifest = json.loads((folder / "manifest.json").read_text())
        scenes.append({"folder": folder, "manifest": manifest,
                       "sha256": sha256((folder / "manifest.json").read_bytes()).hexdigest()})
    return scenes


def masks_for(strategy: str, maskers: dict, qpos, shapes, images) -> dict[str, np.ndarray]:
    if strategy == "none":
        return {camera: np.zeros((height, width), dtype=bool)
                for camera, (width, height) in shapes.items()}
    if strategy == "oracle":
        return {camera: np.isin(frame["on_labels"], HUMAN_CODES)
                for camera, frame in images.items()}
    return {camera: mask > 0 for camera, mask in
            maskers[strategy].render_masks(qpos, shapes).items()}


def overlay(image, mask, colour=(40, 40, 255)):
    out = image.copy()
    out[mask] = (0.45 * out[mask] + 0.55 * np.asarray(colour)).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    parser.add_argument("--gallery", nargs="+",
                        default=["cal_rear", "cal_left", "cal_right",
                                 "rear_backlit", "lean_warm"])
    parser.add_argument("--save-masks", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(exist_ok=True)

    metadata = json.loads((args.render / "render_metadata.json").read_text())
    codes = metadata["class_codes"]
    minimum = json.loads((args.render / "config.json").read_text())["minimum_visible_pixels"]
    ratio = json.loads((args.render / "config.json").read_text())["visibility_ratio"]
    cameras = [camera for camera in ALL_CAMERAS
               if camera in metadata["cameras"]]
    maskers = {}
    for strategy in args.strategies:
        if strategy in ("none", "oracle"):
            continue
        maskers[strategy] = FlashAlohaMasker(strategy, args.config)

    scenes = load_scenes(args.render)
    rows, multi_rows = [], []
    for scene in scenes:
        manifest = scene["manifest"]
        for item in manifest["frames"]:
            frame_id = item["frame"]
            folder = scene["folder"] / f"frame_{frame_id:04d}"
            shapes = {camera: (480, 360) for camera in cameras}
            images = {}
            for camera in cameras:
                images[camera] = load_frame(folder, camera)
                height, width = images[camera]["on_labels"].shape
                shapes[camera] = (width, height)
            qpos = np.asarray(item["joints_rad"], dtype=np.float64)
            required = required_parts(item["phase"])
            for strategy in args.strategies:
                masks = masks_for(strategy, maskers, qpos, shapes, images)
                per_camera = {}
                for camera in cameras:
                    metrics = score_mask(masks[camera], images[camera])
                    per_camera[camera] = metrics
                    rows.append({
                        "strategy": strategy, "dtype": "oracle" if strategy == "oracle"
                        else "none" if strategy == "none" else "projected",
                        "case": manifest["id"], "split": manifest["split"],
                        "pose": manifest["pose"], "outfit": manifest["outfit"],
                        "phase": item["phase"], "frame": frame_id, "camera": camera,
                        **metrics,
                    })
                for subset_name, subset in (
                        ("policy", [c for c in POLICY_CAMERAS if c in cameras]),
                        ("all", cameras)):
                    single = any(all(part_available(per_camera[camera], part, minimum[part], ratio)
                                     for part in required) for camera in subset)
                    per_part = all(any(part_available(per_camera[camera], part,
                                                      minimum[part], ratio)
                                       for camera in subset) for part in required)
                    multi_rows.append({
                        "strategy": strategy, "case": manifest["id"],
                        "split": manifest["split"], "pose": manifest["pose"],
                        "phase": item["phase"], "frame": frame_id, "views": subset_name,
                        "single_view_all_parts": bool(single),
                        "parts_any_view": bool(per_part),
                        "operator_residual_pct": float(np.mean(
                            [per_camera[camera]["operator_residual_pct"] for camera in subset])),
                        "operator_coverage_min": float(min(
                            (per_camera[camera]["operator_coverage"] or 0.0)
                            for camera in subset)),
                    })
                if args.save_masks and manifest["id"] in args.gallery \
                        and item["phase"] == "grasp":
                    for camera in ("flash_overhead", "flash_wrist"):
                        target = args.out / "masks" / manifest["id"]
                        target.mkdir(parents=True, exist_ok=True)
                        Image.fromarray((masks[camera] * 255).astype(np.uint8)).save(
                            target / f"frame_{frame_id:04d}_{camera}_{strategy}.png")

    write_csv(args.out / "frame_metrics.csv", rows)
    write_csv(args.out / "multiview.csv", multi_rows)

    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["strategy"], row["dtype"], row["split"], row["camera"])
        for metric in ("operator_coverage", "mask_precision", "mask_pct",
                       "operator_residual_pct", "raw_rgb_mae", "masked_rgb_mae",
                       "difference_removed", "object_visible_ratio",
                       "gripper_visible_ratio", "plate_visible_ratio",
                       "object_visible_px", "plate_visible_px"):
            grouped[key][metric].append(row[metric])
    camera_rows = []
    for (strategy, dtype, split, camera), values in sorted(grouped.items()):
        row = {"strategy": strategy, "dtype": dtype, "split": split, "camera": camera,
               "frames": len(values["operator_coverage"])}
        for metric, series in values.items():
            row[metric] = mean(series)
        camera_rows.append(row)
    write_csv(args.out / "strategy_camera.csv", camera_rows)

    multi = defaultdict(lambda: defaultdict(list))
    for row in multi_rows:
        key = (row["strategy"], row["split"], row["views"])
        for metric in ("single_view_all_parts", "parts_any_view",
                       "operator_residual_pct", "operator_coverage_min"):
            multi[key][metric].append(row[metric])
    multi_rows_out = []
    for (strategy, split, views), values in sorted(multi.items()):
        multi_rows_out.append({
            "strategy": strategy, "split": split, "views": views,
            "frames": len(values["single_view_all_parts"]),
            "single_view_all_parts": float(np.mean(values["single_view_all_parts"])),
            "parts_any_view": float(np.mean(values["parts_any_view"])),
            "operator_residual_pct": mean(values["operator_residual_pct"]),
            "operator_coverage_min": mean(values["operator_coverage_min"]),
        })
    write_csv(args.out / "multiview_summary.csv", multi_rows_out)

    summary = {
        "render": str(args.render.resolve()),
        "config": str(args.config.resolve()),
        "frames": sum(len(scene["manifest"]["frames"]) for scene in scenes),
        "scenes": len(scenes),
        "cameras": cameras,
        "strategies": list(args.strategies),
        "policy_cameras": list(POLICY_CAMERAS),
        "minimum_visible_pixels": minimum,
        "visibility_ratio": ratio,
        "multi_view": multi_rows_out,
        "camera_means": camera_rows,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    plot_coverage(camera_rows, args.out / "figures")
    plot_tasks(camera_rows, args.out / "figures")
    plot_alignment(camera_rows, args.out / "figures")
    plot_multi(multi_rows_out, args.out / "figures")
    plot_pose_coverage(rows, args.out / "figures")
    make_gallery(args.render, scenes, args.config, args.gallery,
                 args.out / "figures")
    print(json.dumps({row["strategy"]: {
        "coverage_overhead": next((item["operator_coverage"] for item in camera_rows
                                   if item["strategy"] == row["strategy"]
                                   and item["camera"] == "flash_overhead"
                                   and item["split"] == "test"), None),
        "residual_policy": next((item["operator_residual_pct"] for item in multi_rows_out
                                 if item["strategy"] == row["strategy"]
                                 and item["views"] == "policy"
                                 and item["split"] == "test"), None),
    } for row in multi_rows_out}, indent=2))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _strategies(rows, camera=None):
    order = [name for name in STRATEGIES
             if any(row["strategy"] == name for row in rows)]
    return order


def plot_coverage(rows, out: Path):
    test = [row for row in rows if row["split"] == "test" and row["camera"] == "flash_overhead"]
    order = _strategies(test)
    fig, axis = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(order))
    coverage = [next((row["operator_coverage"] for row in test if row["strategy"] == name), 0)
                for name in order]
    area = [next((row["mask_pct"] for row in test if row["strategy"] == name), 0)
            for name in order]
    axis.bar(x - 0.2, coverage, 0.4, label="operator coverage",
             color=[COLORS.get(name, "#333333") for name in order])
    axis.bar(x + 0.2, area, 0.4, label="masked fraction", color="#c9c9c9")
    axis.set_xticks(x, order, rotation=35, ha="right")
    axis.set_ylabel("fraction")
    axis.set_title("Flash ALOHA masks on the LiteArm overhead view (holdout)")
    axis.legend(frameon=False)
    axis.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "mask_coverage.png", dpi=160)
    plt.close(fig)


def plot_tasks(rows, out: Path):
    cameras = ["flash_overhead", "flash_wrist"]
    test_rows = [row for row in rows if row["split"] == "test"
                 and row["camera"] in cameras and row["dtype"] == "projected"]
    order = _strategies(test_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for axis, camera in zip(axes, cameras):
        subset = [row for row in test_rows if row["camera"] == camera]
        x = np.arange(len(order))
        for offset, part, colour in ((-0.24, "object", "#2ca02c"),
                                     (0.0, "gripper", "#1f77b4"),
                                     (0.24, "plate", "#ff7f0e")):
            values = [next((row[f"{part}_visible_ratio"] for row in subset
                            if row["strategy"] == name), 0) or 0 for name in order]
            axis.bar(x + offset, values, 0.24, label=part, color=colour)
        axis.set_xticks(x, order, rotation=35, ha="right")
        axis.set_ylim(0, 1.02)
        axis.set_title(camera)
        axis.set_ylabel("visible fraction after masking")
        axis.legend(frameon=False, ncol=3)
    fig.suptitle("Task pixels kept by each strategy (holdout, projected masks)")
    fig.tight_layout()
    fig.savefig(out / "task_preservation.png", dpi=160)
    plt.close(fig)


def plot_alignment(rows, out: Path):
    test = [row for row in rows if row["split"] == "test"
            and row["camera"] in ("flash_overhead", "flash_wrist")]
    order = _strategies(test)
    fig, axis = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(order))
    for offset, camera, colour in ((-0.2, "flash_overhead", "#1f77b4"),
                                   (0.2, "flash_wrist", "#ff7f0e")):
        values = [next((row["masked_rgb_mae"] for row in test
                        if row["strategy"] == name and row["camera"] == camera), 0) or 0
                  for name in order]
        axis.bar(x + offset, values, 0.4, label=camera, color=colour)
    axis.set_xticks(x, order, rotation=35, ha="right")
    axis.set_ylabel("masked operator/clean RGB MAE (0-255)")
    axis.set_title("Residual train/deploy difference after masking (holdout)")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "domain_alignment.png", dpi=160)
    plt.close(fig)


def plot_multi(rows, out: Path):
    test = [row for row in rows if row["split"] == "test" and row["views"] == "policy"]
    order = _strategies(test)
    fig, axis = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(order))
    single = [next((row["single_view_all_parts"] for row in test
                    if row["strategy"] == name), 0) for name in order]
    parts = [next((row["parts_any_view"] for row in test
                   if row["strategy"] == name), 0) for name in order]
    axis.bar(x - 0.2, single, 0.4, label="one view sees every required part",
             color="#4c72b0")
    axis.bar(x + 0.2, parts, 0.4, label="each part visible in some view",
             color="#55a868")
    axis.set_xticks(x, order, rotation=35, ha="right")
    axis.set_ylim(0, 1.02)
    axis.set_ylabel("fraction of holdout states")
    axis.set_title("Task availability after masking, overhead + wrist")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "multi_view.png", dpi=160)
    plt.close(fig)


def plot_pose_coverage(rows, out: Path):
    poses = ["rear", "left", "right", "lean"]
    strategies = ["end_effector", "end_effector_tuned"]
    test = [row for row in rows if row["split"] == "test"
            and row["camera"] == "flash_overhead"]
    fig, axis = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(poses))
    for offset, strategy in zip((-0.2, 0.2), strategies):
        values = []
        for pose in poses:
            subset = [row for row in test
                      if row["strategy"] == strategy and row["pose"] == pose]
            values.append(np.mean([row["operator_coverage"] or 0.0 for row in subset])
                          if subset else 0.0)
        axis.bar(x + offset, values, 0.4, label=strategy,
                 color=COLORS.get(strategy))
    axis.set_xticks(x, poses)
    axis.set_ylim(0, 1.02)
    axis.set_ylabel("operator coverage (overhead)")
    axis.set_title("The wrist-following rectangle only follows the calibrated stance")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "pose_coverage.png", dpi=160)
    plt.close(fig)


def make_gallery(render: Path, scenes, config, names, out: Path):
    chosen = []
    for scene in scenes:
        if scene["manifest"]["id"] not in names:
            continue
        for item in scene["manifest"]["frames"]:
            if item["phase"] == "grasp":
                chosen.append((scene, item))
                break
    if not chosen:
        return
    strategies = ["end_effector", "end_effector_tuned"]
    maskers = {name: FlashAlohaMasker(name, config) for name in strategies}
    fig, axes = plt.subplots(len(chosen), 5, figsize=(14, 2.8 * len(chosen)))
    if len(chosen) == 1:
        axes = np.asarray([axes])
    for row, (scene, item) in enumerate(chosen):
        folder = scene["folder"] / f"frame_{item['frame']:04d}"
        camera = "flash_overhead"
        frame = load_frame(folder, camera)
        shape = {camera: (frame["on_labels"].shape[1], frame["on_labels"].shape[0])}
        shipped = masks_for("end_effector", maskers, np.asarray(item["joints_rad"]),
                            shape, {camera: frame})[camera]
        tuned = masks_for("end_effector_tuned", maskers, np.asarray(item["joints_rad"]),
                          shape, {camera: frame})[camera]
        masked_on = frame["on_rgb"].copy(); masked_on[tuned] = 0
        masked_off = frame["off_rgb"].copy(); masked_off[tuned] = 0
        panels = [(frame["on_rgb"], "operator present"),
                  (overlay(frame["on_rgb"], shipped), "paper rectangle"),
                  (overlay(frame["on_rgb"], tuned), "tuned rectangle"),
                  (masked_on, "masked training input"),
                  (masked_off, "masked deployment input")]
        for column, (image, title) in enumerate(panels):
            axes[row, column].imshow(image[..., ::-1])
            axes[row, column].set_axis_off()
            axes[row, column].set_title(f"{scene['manifest']['id']} · {title}",
                                        fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "mask_gallery.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
