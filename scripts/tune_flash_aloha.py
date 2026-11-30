"""Offline tuner for the Flash ALOHA overhead wrist rectangle.

Upstream ships ``scripts/setup/tune_masking.py``: it edits a strategy's polygon
on recorded episodes and saves a complete config beside the original.  This is
the headless equivalent for the LiteArm rig.  It only reads the calibration
split (``cal_*`` scenes) and writes ``masking.tuned.yaml``; holdout scenes are
never used to choose the polygon.

Objective: maximise operator coverage subject to keeping the gripper, object
and plate at or above ``--min-task-ratio`` of their clean pixels, then prefer
the smaller mask.
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.flash_aloha import FlashAlohaMasker, load_masking_config
from occlusion_masking.flash_aloha_eval import load_frame, score_mask


def calibration_frames(render: Path, cases: list[str], camera: str):
    frames = []
    for case in cases:
        folder = render / case
        manifest = json.loads((folder / "manifest.json").read_text())
        for row in manifest["frames"]:
            if not row.get("joints_rad"):
                continue
            frames.append({
                "case": case, "frame": row["frame"],
                "qpos": np.asarray(row["joints_rad"], dtype=np.float64),
                "images": load_frame(folder / f"frame_{row['frame']:04d}", camera),
            })
    return frames


def evaluate(masker: FlashAlohaMasker, frames, camera, shape):
    rows = []
    for item in frames:
        mask = masker.render_masks(item["qpos"], {camera: shape})[camera] > 0
        rows.append(score_mask(mask, item["images"]))
    def mean(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return float(np.mean(values)) if values else None
    def worst(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return float(np.min(values)) if values else None
    return {
        "frames": len(rows),
        "operator_coverage": mean("operator_coverage"),
        "operator_coverage_worst": worst("operator_coverage"),
        "mask_precision": mean("mask_precision"),
        "mask_pct": mean("mask_pct"),
        "object_ratio": mean("object_visible_ratio"),
        "object_ratio_worst": worst("object_visible_ratio"),
        "gripper_ratio": mean("gripper_visible_ratio"),
        "gripper_ratio_worst": worst("gripper_visible_ratio"),
        "plate_ratio": mean("plate_visible_ratio"),
        "plate_ratio_worst": worst("plate_visible_ratio"),
        "operator_residual_pct": mean("operator_residual_pct"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--camera", default="flash_overhead")
    parser.add_argument("--cases", nargs="+", default=["cal_rear", "cal_left", "cal_right"])
    parser.add_argument("--min-task-ratio", type=float, default=0.95)
    parser.add_argument("--protect", nargs="+", default=["object", "plate"],
                        choices=["object", "gripper", "plate"],
                        help="parts the mask may not hide (the overhead view may "
                             "hide the arm and gripper behind the wrist)")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    document = load_masking_config(args.config)
    raw = yaml.safe_load(args.config.read_text())
    shape = tuple(document["calibration"]["image_size"])  # width, height
    frames = calibration_frames(args.render, args.cases, args.camera)
    masker = FlashAlohaMasker("end_effector_tuned", args.config)
    operation = next(op for op in masker.operations if "project" in op)["project"]

    x_fronts = (0.10, 0.05, 0.02, 0.0, -0.02)
    x_backs = (0.40, 0.55, 0.70)
    y_halves = (0.15, 0.20, 0.25, 0.30)
    y_centres = (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10)
    # The upstream rectangle is 0.1 m *below* its wrist frame.  The LiteArm
    # operator's forearm is above the wrist, so the grid spans both signs.
    z_values = (-0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    candidates = []
    for x_front, x_back, y_half, y_centre, z in itertools.product(
            x_fronts, x_backs, y_halves, y_centres, z_values):
        corners = [[x_front, y_centre - y_half, z], [x_front, y_centre + y_half, z],
                   [-x_back, y_centre + y_half, z], [-x_back, y_centre - y_half, z]]
        operation["corners"] = corners
        metrics = evaluate(masker, frames, args.camera, shape)
        rows = [metrics[f"{part}_ratio_worst"] for part in args.protect]
        rows = [value for value in rows if value is not None]
        feasible = bool(rows) and min(rows) >= args.min_task_ratio
        candidates.append({
            "x_front": x_front, "x_back": -x_back, "y_centre": y_centre,
            "y_half": y_half, "z": z, "corners": corners,
            "feasible": feasible, **metrics,
        })

    feasible = [row for row in candidates if row["feasible"]]
    pool = feasible or candidates
    best = max(pool, key=lambda row: (row["operator_coverage"], -row["mask_pct"]))

    # The YAML anchors make the definition and the strategies share one object;
    # deepcopy preserves that alias, so one edit updates every user.
    tuned = copy.deepcopy(raw)
    tuned["definitions"]["overhead_wrist_rectangle_tuned"]["project"]["corners"] = \
        copy.deepcopy(best["corners"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(tuned, sort_keys=False))
    report_path = args.report or (args.out.parent / "tuning_report.json")
    report = {
        "render": str(args.render.resolve()),
        "config": str(args.config.resolve()),
        "output": str(args.out.resolve()),
        "cases": args.cases,
        "camera": args.camera,
        "min_task_ratio": args.min_task_ratio,
        "candidates": len(candidates),
        "feasible": len(feasible),
        "selected": best,
        "top_feasible": sorted(feasible, key=lambda row: row["operator_coverage"],
                               reverse=True)[:10],
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    csv_path = report_path.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    plot_tuning(candidates, best, report_path.with_suffix(".png"))
    print(json.dumps({key: report[key] for key in
                      ("candidates", "feasible", "selected")}, indent=2))


def plot_tuning(candidates, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    feasible = [row for row in candidates if row["feasible"]]
    blocked = [row for row in candidates if not row["feasible"]]
    for axis, ykey, ylabel in (
            (axes[0], "operator_coverage", "operator coverage"),
            (axes[1], "plate_ratio_worst", "worst plate visible ratio")):
        axis.scatter([row["mask_pct"] for row in blocked],
                     [row[ykey] or 0.0 for row in blocked],
                     s=6, c="#d9d9d9", label="violates task constraint")
        axis.scatter([row["mask_pct"] for row in feasible],
                     [row[ykey] or 0.0 for row in feasible],
                     s=6, c="#2ca02c", label="feasible")
        axis.scatter([best["mask_pct"]], [best[ykey] or 0.0], s=90,
                     marker="*", c="#d62728", label="selected")
        axis.set_xlabel("masked image fraction")
        axis.set_ylabel(ylabel)
    axes[0].set_title("Coverage / mask-area trade-off")
    axes[1].set_title("Coverage / task-preservation trade-off")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
