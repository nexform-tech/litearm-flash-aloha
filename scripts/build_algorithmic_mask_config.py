#!/usr/bin/env python3
"""Build a calibrated FlashTransform mask config and measure operator coverage.

The config is generated from the MuJoCo scene used by the collectors, so the
front-camera calibration matches the archived collection.  Candidate strategies
combine the FK-projected wrist rectangle from the shipped Flash ALOHA config
with a fixed wrist-camera band that covers the operator's fingers.  Coverage is
measured against the simulator's operator segmentation and the task surfaces.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SIM_PROJECT = ROOT.parent / "litearm-vla-sim"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SIM_PROJECT / "src"))
sys.path.insert(0, str(ROOT.parent / "mujoco_sim_system/src"))

from occlusion_masking.flash_aloha import FlashAlohaMasker  # noqa: E402
from occlusion_masking.simulation import mujoco as mujoco_scene  # noqa: E402
from occlusion_masking.simulation.visibility import OPERATOR_GROUP  # noqa: E402

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
CANDIDATES = {
    "operator_mask": [
        {"project": {"camera": "overhead", "frame": "wrist", "arm": "self",
                     "corners": [[0.0, -0.2, -0.1], [0.0, 0.2, -0.1],
                                 [-0.6, 0.2, -0.1], [-0.6, -0.2, -0.1]]}},
        {"region": {"camera": "wrist", "x": [0.0, 1.0], "y": [0.0, 0.42]}},
    ],
    "operator_mask_wide": [
        {"project": {"camera": "overhead", "frame": "wrist", "arm": "self",
                     "corners": [[0.1, -0.3, -0.1], [0.1, 0.3, -0.1],
                                 [-0.7, 0.3, -0.1], [-0.7, -0.3, -0.1]]}},
        {"region": {"camera": "wrist", "x": [0.0, 1.0], "y": [0.0, 0.52]}},
    ],
    "operator_mask_regions": [
        {"region": {"camera": "overhead", "x": [0.12, 0.88], "y": [0.0, 0.28]}},
        {"region": {"camera": "wrist", "x": [0.0, 1.0], "y": [0.0, 0.42]}},
    ],
    "operator_mask_fwd": [
        {"project": {"camera": "overhead", "frame": "wrist", "arm": "self",
                     "corners": [[0.12, -0.22, -0.1], [0.12, 0.22, -0.1],
                                 [-0.6, 0.22, -0.1], [-0.6, -0.22, -0.1]]}},
        {"region": {"camera": "wrist", "x": [0.0, 1.0], "y": [0.0, 0.42]}},
    ],
    "operator_mask_fwd_wide": [
        {"project": {"camera": "overhead", "frame": "wrist", "arm": "self",
                     "corners": [[0.16, -0.28, -0.1], [0.16, 0.28, -0.1],
                                 [-0.6, 0.28, -0.1], [-0.6, -0.28, -0.1]]}},
        {"region": {"camera": "wrist", "x": [0.0, 1.0], "y": [0.0, 0.48]}},
    ],
}


def load_scene(run: Path, arm_root: Path):
    collection = json.loads((run / "collection.json").read_text(encoding="utf-8"))
    if collection.get("operator") != "rear":
        raise ValueError("the source collection must have been recorded with the rear operator")
    arm_source = arm_root.resolve() / "src"
    gripper = Path(collection["gripper"]["source"])
    os.environ["LITEARM_SIM_MODEL"] = str(arm_source / "litearm_mujoco/assets/litearm7.xml")
    os.environ["LITEGRIP_SIM_MODEL"] = str(gripper.parent / "assets/litegrip.xml")
    from litearm_vla_sim.scene import CAM_WRIST

    contract = mujoco_scene.CollectionContract.from_sources(Path(collection["reference_contract"]), gripper)
    model = mujoco_scene.build_scene(contract)
    return collection, contract, model, CAM_WRIST


def build_config(run: Path, output: Path, arm_root: Path, mask_model: Path) -> Path:
    collection, contract, model, wrist_camera = load_scene(run, arm_root)
    output.mkdir(parents=True)
    with mujoco.Renderer(model, width=contract.width, height=contract.height) as renderer:
        replay = mujoco_scene.Replay(model, renderer)
        source = mujoco_scene.write_projection_config(replay, output, collection["camera"], contract, mask_model)
    document = yaml.safe_load(source.read_text())
    document["strategies"].update({name: ops for name, ops in CANDIDATES.items()})
    path = output / "algorithmic_masking.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    print(f"wrote {path}")
    return path


def measure(run: Path, config: Path, output: Path, arm_root: Path, episodes: int, frames: int) -> None:
    collection, contract, model, wrist_camera = load_scene(run, arm_root)
    output.mkdir(parents=True, exist_ok=True)
    surface_ids = [model.geom(key).id for key in ("table", "plate", "object_geom")]
    cube_id = model.geom("object_geom").id
    operator_ids = np.flatnonzero(model.geom_group == OPERATOR_GROUP).tolist()
    maskers = {name: FlashAlohaMasker(name, config) for name in CANDIDATES}
    rows = []
    with mujoco.Renderer(model, width=contract.width, height=contract.height) as renderer:
        replay = mujoco_scene.Replay(model, renderer)
        for episode in range(0, len(collection["episodes"]), max(1, len(collection["episodes"]) // episodes)):
            trace = np.load(run / "traces" / f"episode_{episode:04d}.npz")
            for row in np.linspace(0, len(trace["state"]) - 1, frames).astype(int):
                state = trace["state"][row]
                replay.set_pose(trace["qpos"][row], float(state[7]) / contract.gripper_span_rad)
                ids = {}
                for camera, label in ((collection["camera"], "front"), (wrist_camera, "wrist")):
                    seg = replay.image(camera, operator=True, segmentation=True)
                    ids[label] = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM),
                                          seg[:, :, 0], -1)
                shapes = {FRONT: (contract.width, contract.height), WRIST: (contract.width, contract.height)}
                for name, masker in maskers.items():
                    masks = masker.render_masks(state[:7], shapes)
                    front_mask = masks[FRONT] > 0
                    wrist_mask = masks[WRIST] > 0
                    cube = ids["front"] == cube_id
                    work = np.isin(ids["front"], surface_ids)
                    rows.append({
                        "episode": episode, "frame": int(row), "phase": str(trace["phase"][row]),
                        "strategy": name,
                        "front_mask_fraction": float(front_mask.mean()),
                        "wrist_mask_fraction": float(wrist_mask.mean()),
                        "front_operator_fraction": float(np.isin(ids["front"], operator_ids).mean()),
                        "wrist_operator_fraction": float(np.isin(ids["wrist"], operator_ids).mean()),
                        "front_operator_remaining": int((np.isin(ids["front"], operator_ids) & ~front_mask).sum()),
                        "wrist_operator_remaining": int((np.isin(ids["wrist"], operator_ids) & ~wrist_mask).sum()),
                        "front_cube_remaining": int((cube & ~front_mask).sum()),
                        "front_work_remaining": int((work & ~front_mask).sum()),
                    })
                    if episode % max(1, len(collection["episodes"]) // episodes) == 0 and row == int(
                            np.linspace(0, len(trace["state"]) - 1, frames)[frames // 2]):
                        for camera, label, mask in ((collection["camera"], "front", front_mask),
                                                    (wrist_camera, "wrist", wrist_mask)):
                            raw = replay.image(camera, operator=True)
                            vis = np.concatenate((raw, np.repeat((mask * 255).astype(np.uint8)[:, :, None],
                                                                 3, axis=2),
                                                  np.where(mask[:, :, None], 0, raw)), axis=1)
                            cv2.imwrite(str(output / f"ep{episode:03d}_{label}_{name}.png"),
                                        cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    summary = {}
    for name in CANDIDATES:
        selected = [row for row in rows if row["strategy"] == name]
        summary[name] = {
            "front_mask_fraction": float(np.mean([r["front_mask_fraction"] for r in selected])),
            "wrist_mask_fraction": float(np.mean([r["wrist_mask_fraction"] for r in selected])),
            "front_operator_remaining_mean": float(np.mean([r["front_operator_remaining"] for r in selected])),
            "wrist_operator_remaining_mean": float(np.mean([r["wrist_operator_remaining"] for r in selected])),
            "front_operator_total_mean": float(np.mean([r["front_operator_fraction"] for r in selected])) * 640 * 480,
            "wrist_operator_total_mean": float(np.mean([r["wrist_operator_fraction"] for r in selected])) * 640 * 480,
            "front_cube_remaining_min": int(min(r["front_cube_remaining"] for r in selected)),
            "front_work_remaining_mean": float(np.mean([r["front_work_remaining"] for r in selected])),
        }
    (output / "coverage_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    config_parser = modes.add_parser("config")
    config_parser.add_argument("--run", type=Path, required=True)
    config_parser.add_argument("--out", type=Path, required=True)
    config_parser.add_argument("--arm-root", type=Path, required=True)
    config_parser.add_argument("--mask-model", type=Path,
                               default=SIM_PROJECT / "isaac_usd/mjcf/litearm7_gripper.xml")
    measure_parser = modes.add_parser("coverage")
    measure_parser.add_argument("--run", type=Path, required=True)
    measure_parser.add_argument("--config", type=Path, required=True)
    measure_parser.add_argument("--out", type=Path, required=True)
    measure_parser.add_argument("--arm-root", type=Path, required=True)
    measure_parser.add_argument("--episodes", type=int, default=4)
    measure_parser.add_argument("--frames", type=int, default=6)
    args = parser.parse_args()
    if args.mode == "config":
        build_config(args.run.resolve(), args.out.resolve(), args.arm_root, args.mask_model)
    else:
        measure(args.run.resolve(), args.config.resolve(), args.out.resolve(),
                args.arm_root, args.episodes, args.frames)


if __name__ == "__main__":
    main()
