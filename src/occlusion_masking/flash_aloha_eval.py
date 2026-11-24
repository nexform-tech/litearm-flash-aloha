"""Metrics for the Flash ALOHA masking reproduction on paired LiteArm renders.

The renders hold a semantically labelled "operator present" image and the same
state without the operator.  A mask is computed from that state's joints; these
helpers score how much of the operator it hides, how many task pixels it costs,
and how much of the paired train/deploy difference it removes.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CLASS_CODES = {
    "BACKGROUND": 0, "UNLABELLED": 1, "gripper": 2, "object": 3, "plate": 4,
    "table": 5, "floor": 6, "robot": 7, "operator_body": 8, "operator_arm": 9,
    "operator_hand": 10, "props": 11,
}
HUMAN_CODES = (CLASS_CODES["operator_body"], CLASS_CODES["operator_arm"],
               CLASS_CODES["operator_hand"])
PARTS = ("object", "gripper", "plate")


def load_frame(folder: Path, camera: str) -> dict[str, np.ndarray]:
    """The two RGB images and two semantic label images for one camera."""
    def image(name, flags):
        value = cv2.imread(str(folder / name), flags)
        if value is None:
            raise FileNotFoundError(folder / name)
        return value

    return {
        "on_labels": image(f"{camera}_operator_labels.png", cv2.IMREAD_GRAYSCALE),
        "off_labels": image(f"{camera}_clean_labels.png", cv2.IMREAD_GRAYSCALE),
        "on_rgb": image(f"{camera}_operator.png", cv2.IMREAD_COLOR),
        "off_rgb": image(f"{camera}_clean.png", cv2.IMREAD_COLOR),
    }


def score_mask(mask: np.ndarray, frame: dict[str, np.ndarray]) -> dict:
    """Coverage, over-masking, task preservation and removed domain shift."""
    mask = np.asarray(mask, dtype=bool)
    on, off = frame["on_labels"], frame["off_labels"]
    human = np.isin(on, HUMAN_CODES)
    human_px = int(human.sum())
    mask_px = int(mask.sum())
    covered = int((mask & human).sum())
    rows = {
        "pixels": int(mask.size),
        "operator_px": human_px,
        "operator_pct": float(human.mean()),
        "mask_px": mask_px,
        "mask_pct": float(mask.mean()),
        "operator_coverage": covered / human_px if human_px else None,
        "mask_precision": covered / mask_px if mask_px else None,
        "operator_residual_pct": float((human & ~mask).mean()),
    }
    for part in PARTS:
        reference = off == CLASS_CODES[part]
        count = int(reference.sum())
        visible = int((reference & ~mask).sum())
        rows[f"{part}_clean_px"] = count
        rows[f"{part}_visible_px"] = visible
        rows[f"{part}_masked_px"] = count - visible
        rows[f"{part}_visible_ratio"] = visible / count if count else None

    error = np.abs(frame["on_rgb"].astype(np.int16)
                   - frame["off_rgb"].astype(np.int16)).mean(axis=2)
    raw = float(error.mean())
    masked_error = error.copy()
    masked_error[mask] = 0.0  # both images are zeroed at mask pixels
    rows.update({
        "raw_rgb_mae": raw,
        "raw_rgb_mae_inside": float(error[mask].mean()) if mask_px else 0.0,
        "raw_rgb_mae_outside": float(error[~mask].mean()) if (~mask).any() else 0.0,
        "masked_rgb_mae": float(masked_error.mean()),
        "masked_rgb_mae_outside": rows.get("raw_rgb_mae_outside"),
        "difference_removed": 1.0 - float(masked_error.mean()) / raw if raw else 0.0,
    })
    return rows


def required_parts(phase: str | None) -> tuple[str, ...]:
    return PARTS if phase == "place" else PARTS[:2]


def part_available(row: dict, part: str, minimum: int, ratio: float) -> bool:
    visible = row.get(f"{part}_visible_px", 0)
    reference = row.get(f"{part}_clean_px", 0)
    return (reference >= minimum and visible >= minimum
            and (row.get(f"{part}_visible_ratio") or 0.0) >= ratio)
