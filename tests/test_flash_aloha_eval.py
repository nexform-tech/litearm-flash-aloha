"""Metrics used by the Flash ALOHA reproduction."""
from __future__ import annotations

import numpy as np

from occlusion_masking.flash_aloha_eval import (
    CLASS_CODES, part_available, required_parts, score_mask,
)


def make_frame(on: np.ndarray, off: np.ndarray, rgb_on=None, rgb_off=None):
    return {
        "on_labels": on.astype(np.uint8),
        "off_labels": off.astype(np.uint8),
        "on_rgb": rgb_on if rgb_on is not None else np.zeros((*on.shape, 3), np.uint8),
        "off_rgb": rgb_off if rgb_off is not None else np.zeros((*on.shape, 3), np.uint8),
    }


def test_score_mask_splits_coverage_precision_and_task():
    human = CLASS_CODES["operator_hand"]
    obj = CLASS_CODES["object"]
    on = np.full((4, 4), CLASS_CODES["table"], np.uint8)
    on[:2, :2] = human
    off = np.full((4, 4), CLASS_CODES["table"], np.uint8)
    off[2:, :2] = obj
    mask = np.zeros((4, 4), bool)
    mask[:2, :1] = True  # half of the human, no object
    metrics = score_mask(mask, make_frame(on, off))
    assert metrics["operator_px"] == 4
    assert metrics["operator_coverage"] == 0.5
    assert metrics["mask_precision"] == 1.0
    assert metrics["object_visible_ratio"] == 1.0
    assert metrics["object_masked_px"] == 0
    assert metrics["masked_rgb_mae"] == 0.0


def test_score_mask_reports_masked_task_pixels_and_difference():
    human = CLASS_CODES["operator_hand"]
    obj = CLASS_CODES["object"]
    on = np.full((2, 2), human, np.uint8)
    off = np.full((2, 2), obj, np.uint8)
    on_rgb = np.full((2, 2, 3), 10, np.uint8)
    off_rgb = np.full((2, 2, 3), 30, np.uint8)
    mask = np.array([[True, False], [False, False]])
    metrics = score_mask(mask, make_frame(on, off, on_rgb, off_rgb))
    assert metrics["object_visible_px"] == 3
    assert metrics["object_visible_ratio"] == 0.75
    assert metrics["raw_rgb_mae"] == 20.0
    # One of four pixels is zeroed in both images; the remaining 3 keep MAE 20.
    assert metrics["masked_rgb_mae"] == 15.0
    assert metrics["difference_removed"] == 0.25


def test_part_availability_needs_pixels_and_ratio():
    row = {"object_clean_px": 100, "object_visible_px": 90,
           "object_visible_ratio": 0.9}
    assert part_available(row, "object", minimum=80, ratio=0.8)
    assert not part_available(row, "object", minimum=95, ratio=0.8)
    assert not part_available({**row, "object_visible_ratio": 0.5},
                              "object", minimum=80, ratio=0.8)
    assert not part_available({"object_clean_px": 0, "object_visible_px": 0,
                               "object_visible_ratio": None},
                              "object", minimum=1, ratio=0.8)
    assert required_parts("place") == ("object", "gripper", "plate")
    assert required_parts("grasp") == ("object", "gripper")
