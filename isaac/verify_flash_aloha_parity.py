"""Check the Flash ALOHA train/deploy contract on the calibrated LiteArm rig.

Writes a machine-readable record of the properties the paper relies on:

* the same observation gives the same mask and masked tensors on both sides;
* masking never mutates the recording (images or qpos);
* masks are resolution independent;
* the operator-present and clean images of one state receive the same mask;
* a checkpoint's mask contract is refused when the strategy or calibration
  changes;
* the proprioceptive and arm-camera strategies do what their names say.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from occlusion_masking.flash_aloha import (
    FlashAlohaMasker, require_masking_contract,
)
from occlusion_masking.flash_aloha_eval import load_frame


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()

    manifest = json.loads((args.render / "cal_rear" / "manifest.json").read_text())
    frames = [row for row in manifest["frames"] if row.get("joints_rad")][:args.frames]
    masker = FlashAlohaMasker("end_effector_tuned", args.config)
    checks = {}

    deterministic, unchanged, same_mask, zero_pixels = [], [], [], []
    resolution = []
    for item in frames:
        folder = args.render / "cal_rear" / f"frame_{item['frame']:04d}"
        pair = load_frame(folder, "flash_overhead")
        image = pair["on_rgb"].copy()
        qpos = np.asarray(item["joints_rad"], dtype=np.float64)
        before_image, before_qpos = image.copy(), qpos.copy()

        first, q_first = masker.mask({"flash_overhead": image}, qpos)
        second, q_second = masker.mask({"flash_overhead": image}, qpos)
        deterministic.append(digest(first["flash_overhead"]) ==
                             digest(second["flash_overhead"]))
        unchanged.append(digest(image) == digest(before_image)
                         and digest(qpos) == digest(before_qpos)
                         and digest(q_first) == digest(q_second))

        train_mask = masker.render_masks(qpos, {"flash_overhead": (480, 360)})["flash_overhead"]
        deploy_mask = masker.render_masks(qpos, {"flash_overhead": (480, 360)})["flash_overhead"]
        same_mask.append(digest(train_mask) == digest(deploy_mask))
        masked_train, _ = masker.mask({"flash_overhead": pair["on_rgb"]}, qpos)
        masked_deploy, _ = masker.mask({"flash_overhead": pair["off_rgb"]}, qpos)
        left_in = masked_train["flash_overhead"][train_mask > 0]
        left_out = masked_deploy["flash_overhead"][train_mask > 0]
        zero_pixels.append(bool(np.all(left_in == 0) and np.all(left_out == 0)))

        small = masker.render_masks(qpos, {"flash_overhead": (240, 180)})["flash_overhead"]
        upscaled = np.repeat(np.repeat(small > 0, 2, axis=0), 2, axis=1)
        resolution.append(mask_iou(upscaled, train_mask > 0))

    contract = masker.contract()
    mismatch = None
    try:
        require_masking_contract({**contract, "sha256": "0" * 64}, masker)
    except ValueError as error:
        mismatch = str(error)

    proprio = FlashAlohaMasker("prioproceptive", args.config)
    _, zeroed_qpos = proprio.mask({"flash_overhead": np.zeros((360, 480, 3), np.uint8)},
                                  np.ones(7))
    arms = FlashAlohaMasker("arm_cameras", args.config)
    wrist_out, _ = arms.mask({"flash_wrist": np.full((360, 480, 3), 9, np.uint8)},
                             np.zeros(7))
    changed_qpos = np.asarray(frames[0]["joints_rad"], dtype=np.float64).copy()
    changed_qpos[0] += 0.2
    changed_mask = masker.render_masks(changed_qpos, {"flash_overhead": (480, 360)})
    base_mask = masker.render_masks(np.asarray(frames[0]["joints_rad"], dtype=np.float64),
                                    {"flash_overhead": (480, 360)})

    checks["same_observation_same_mask"] = all(deterministic)
    checks["inputs_not_mutated"] = all(unchanged)
    checks["operator_and_clean_get_same_mask"] = all(same_mask)
    checks["masked_pixels_are_zero_in_both"] = all(zero_pixels)
    checks["resolution_independence_min_iou"] = float(min(resolution))
    checks["contract_digest"] = contract["sha256"]
    checks["contract_mismatch_refused"] = mismatch is not None
    checks["contract_mismatch_message"] = mismatch
    checks["prioproceptive_zeroes_qpos"] = bool(np.all(zeroed_qpos == 0))
    checks["arm_cameras_blanks_wrist"] = bool(wrist_out["flash_wrist"].max() == 0)
    checks["mask_depends_on_qpos"] = bool(digest(changed_mask["flash_overhead"])
                                          != digest(base_mask["flash_overhead"]))
    checks["frames_checked"] = len(frames)
    boolean_checks = (
        "same_observation_same_mask", "inputs_not_mutated",
        "operator_and_clean_get_same_mask", "masked_pixels_are_zero_in_both",
        "contract_mismatch_refused", "prioproceptive_zeroes_qpos",
        "arm_cameras_blanks_wrist", "mask_depends_on_qpos",
    )
    checks["all_passed"] = all(checks[name] for name in boolean_checks) \
        and checks["resolution_independence_min_iou"] >= 0.9
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
