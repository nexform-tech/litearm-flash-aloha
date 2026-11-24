"""Ablation: translation-only (upstream) vs full link pose in the projection.

Upstream's ``_frame_in_base`` uses the forward-kinematics translation of the
link and the arm-base axes; the link's rotation is discarded.  The prior LiteArm
report asked whether adding the rotation helps.  This script measures both on
the same paired renders, by stance, for the shipped and tuned rectangles.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from occlusion_masking.flash_aloha import FlashAlohaMasker
from occlusion_masking.flash_aloha_eval import load_frame, score_mask

STRATEGIES = ("end_effector", "end_effector_tuned")
METRICS = ("operator_coverage", "mask_pct", "plate_visible_ratio",
           "gripper_visible_ratio", "object_visible_ratio",
           "difference_removed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    scenes = sorted(path for path in args.render.iterdir()
                    if (path / "manifest.json").is_file())
    for strategy in STRATEGIES:
        for full_pose in (False, True):
            masker = FlashAlohaMasker(strategy, args.config, full_pose=full_pose)
            per_pose = {}
            for scene in scenes:
                manifest = json.loads((scene / "manifest.json").read_text())
                for item in manifest["frames"]:
                    frame = load_frame(scene / f"frame_{item['frame']:04d}",
                                       "flash_overhead")
                    mask = masker.render_masks(
                        np.asarray(item["joints_rad"]),
                        {"flash_overhead": (480, 360)})["flash_overhead"] > 0
                    metrics = score_mask(mask, frame)
                    per_pose.setdefault(manifest["pose"], []).append(metrics)
            for pose, values in per_pose.items():
                row = {"strategy": strategy,
                       "projection": "full_pose" if full_pose else "translation",
                       "pose": pose, "frames": len(values)}
                for metric in METRICS:
                    series = [value[metric] for value in values
                              if value[metric] is not None]
                    row[metric] = float(np.mean(series)) if series else None
                rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['strategy']:22s} {row['projection']:12s} {row['pose']:5s} "
              f"cov={row['operator_coverage']:.3f} "
              f"plate={row['plate_visible_ratio'] or 0:.3f} "
              f"grip={row['gripper_visible_ratio'] or 0:.3f}")


if __name__ == "__main__":
    main()
