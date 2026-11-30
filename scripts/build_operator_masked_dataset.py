#!/usr/bin/env python3
"""Rebuild a MuJoCo collection with the simulated operator masked out.

For every recorded frame the tool replays the archived ``qpos`` and opening in
the same MuJoCo scene, hides the operator group, and renders the two camera
streams again.  The resulting Dataset v3.0 keeps the original state, action,
camera names, timestamps, and episode split, and differs from the source only
where the operator and its cast shadow used to be.  Sampled frames also record
the exact operator segmentation and a raw/clean/mask comparison PNG as evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM_PROJECT = ROOT.parent / "litearm-vla-sim"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SIM_PROJECT / "src"))
sys.path.insert(0, str(ROOT.parent / "mujoco_sim_system/src"))

from occlusion_masking.simulation.mujoco import (  # noqa: E402
    CollectionContract, Replay, build_scene,
)
from occlusion_masking.simulation.visibility import OPERATOR_GROUP  # noqa: E402

TASK = "Pick up the small red cube and place it on the green plate."


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write {path}")


def load_scene(run: Path, arm_root: Path):
    collection = json.loads((run / "collection.json").read_text(encoding="utf-8"))
    if collection.get("operator") != "rear":
        raise ValueError("the source collection must have been recorded with the rear operator")
    arm_source = arm_root.resolve() / "src"
    gripper = Path(collection["gripper"]["source"])
    os.environ["LITEARM_SIM_MODEL"] = str(arm_source / "litearm_mujoco/assets/litearm7.xml")
    os.environ["LITEGRIP_SIM_MODEL"] = str(gripper.parent / "assets/litegrip.xml")
    from litearm_vla_sim.scene import CAM_WRIST

    contract = CollectionContract.from_sources(Path(collection["reference_contract"]), gripper)
    if (contract.fps, contract.width, contract.height) != (
        collection["fps"], *collection["image_size_wh"]
    ):
        raise ValueError("the collection and the simulator disagree on cadence or image size")
    model = build_scene(contract)
    return collection, contract, model, CAM_WRIST


def source_rows(run: Path, collection: dict) -> list[dict]:
    import pyarrow.parquet as pq

    dataset = run / "lerobot_v3"
    table = pq.read_table(dataset / "data", columns=["observation.state", "action", "episode_index"]).to_pydict()
    rows = []
    begin = 0
    for record in collection["episodes"]:
        stop = begin + int(record["frames"])
        if set(table["episode_index"][begin:stop]) != {record["episode"]}:
            raise ValueError(f"source episode rows disagree at episode {record['episode']}")
        rows.append((np.asarray(table["observation.state"][begin:stop], dtype=np.float32),
                     np.asarray(table["action"][begin:stop], dtype=np.float32)))
        begin = stop
    if begin != len(table["episode_index"]):
        raise ValueError("the source episode table does not cover every row")
    return rows


def operator_mask(replay: Replay, camera: str, operator_ids: list[int]) -> np.ndarray:
    segmentation = replay.image(camera, operator=True, segmentation=True)
    ids = np.where(segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), segmentation[:, :, 0], -1)
    return np.isin(ids, operator_ids)


def build(args: argparse.Namespace) -> None:
    from importlib.metadata import version

    if version("lerobot") != "0.4.4":
        raise ValueError("use the LeRobot 0.4.4 environment")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import write_info

    run = args.run.resolve()
    output = args.out.resolve()
    if output == run or output.is_relative_to(run):
        raise ValueError("choose an output path outside the source run")
    if output.exists():
        raise FileExistsError(f"choose a fresh output directory: {output}")

    collection, contract, model, wrist_camera = load_scene(run, args.arm_root)
    front_camera = collection["camera"]
    front_key, wrist_key = "observation.images.front", "observation.images.wrist"
    transform = None
    if args.mask_config is not None:
        from occlusion_masking.masking import FlashTransform

        transform = FlashTransform(
            args.mask_config.resolve(), args.mask_strategy,
            {front_key: (contract.width, contract.height), wrist_key: (contract.width, contract.height)},
            list(contract.state_names), args.mask_joint_unit,
        )
    variant = "algmask" if transform is not None else "nohand"
    rows = source_rows(run, collection)
    total = len(collection["episodes"]) if args.limit is None else min(args.limit, len(collection["episodes"]))
    features = {
        "observation.state": {"dtype": "float32", "shape": (8,), "names": list(contract.state_names)},
        "action": {"dtype": "float32", "shape": (8,), "names": list(contract.state_names)},
    }
    for key in ("observation.images.wrist", "observation.images.front"):
        features[key] = {"dtype": "video", "shape": (contract.height, contract.width, 3),
                         "names": ["height", "width", "channels"]}
    output.mkdir(parents=True)
    target = output / "lerobot_v3"
    writer = LeRobotDataset.create(
        f"local/litearm_flash_red_cube_mujoco_{variant}", contract.fps, features,
        root=target, robot_type="litearm_grip_camera", vcodec="h264",
        streaming_encoding=True, encoder_threads=2,
    )
    evidence = output / "evidence"
    evidence.mkdir()
    operator_ids = np.flatnonzero(model.geom_group == OPERATOR_GROUP).tolist()
    rendered_width, rendered_height = collection["image_size_wh"]
    mask_rows, episode_rows = [], []
    completed = False
    try:
        with mujoco.Renderer(model, width=rendered_width, height=rendered_height) as renderer:
            replay = Replay(model, renderer)
            for episode in range(total):
                record = collection["episodes"][episode]
                trace = np.load(run / "traces" / f"episode_{episode:04d}.npz")
                state, action = rows[episode]
                if len(state) != len(trace["state"]) or len(state) != int(record["frames"]):
                    raise ValueError(f"episode {episode}: trace and dataset lengths disagree")
                np.testing.assert_array_equal(state, trace["state"])
                np.testing.assert_array_equal(action, trace["action"])
                affected = 0
                for row in range(len(state)):
                    opening = float(state[row, 7]) / contract.gripper_span_rad
                    replay.set_pose(trace["qpos"][row], opening)
                    if transform is None:
                        front = replay.image(front_camera, operator=False)
                        wrist = replay.image(wrist_camera, operator=False)
                    else:
                        masked = transform({
                            front_key: replay.image(front_camera, operator=True),
                            wrist_key: replay.image(wrist_camera, operator=True),
                        }, state[row])
                        front, wrist = masked[front_key], masked[wrist_key]
                    writer.add_frame({
                        "observation.state": state[row], "action": action[row], "task": TASK,
                        "observation.images.front": front, "observation.images.wrist": wrist,
                    })
                    if row % args.evidence_every == 0 and len(mask_rows) < args.evidence_max:
                        raw_front = replay.image(front_camera, operator=True)
                        raw_wrist = replay.image(wrist_camera, operator=True)
                        front_mask = operator_mask(replay, front_camera, operator_ids)
                        wrist_mask = operator_mask(replay, wrist_camera, operator_ids)
                        diff = np.abs(raw_front.astype(np.int16) - front.astype(np.int16)).max(axis=2) > 0
                        affected += int(front_mask.sum())
                        tag = f"ep{episode:03d}_f{row:03d}"
                        save_rgb(evidence / f"{tag}_front.png",
                                 np.concatenate((raw_front, front,
                                                 np.repeat((front_mask * 255).astype(np.uint8)[:, :, None],
                                                           3, axis=2)), axis=1))
                        save_rgb(evidence / f"{tag}_wrist.png",
                                 np.concatenate((raw_wrist, wrist,
                                                 np.repeat((wrist_mask * 255).astype(np.uint8)[:, :, None],
                                                           3, axis=2)), axis=1))
                        mask_rows.append({
                            "episode": episode, "frame": row,
                            "front_operator_pixels": int(front_mask.sum()),
                            "wrist_operator_pixels": int(wrist_mask.sum()),
                            "front_changed_pixels": int(diff.sum()),
                            "front_operator_fraction": float(front_mask.mean()),
                            "wrist_operator_fraction": float(wrist_mask.mean()),
                        })
                writer.save_episode()
                episode_rows.append({
                    "episode": episode, "split": record["split"], "cell": record["cell"],
                    "frames": int(len(state)), "evidence_front_operator_pixels": affected,
                })
                print(f"masked {episode + 1:03}/{total} frames={len(state)}", flush=True)
        writer.finalize()
        completed = True
    finally:
        if not completed:
            writer.finalize()
    splits = {}
    for name, span in collection["splits"].items():
        begin, end = map(int, span.split(":"))
        if begin >= total:
            continue
        splits[name] = f"{begin}:{min(end, total)}"
    if total == len(collection["episodes"]):
        splits = collection["splits"]
    writer.meta.info["splits"] = splits
    write_info(writer.meta.info, target)
    with (output / "operator_mask_samples.csv").open("x", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(mask_rows[0]) if mask_rows else ["episode"])
        writer_csv.writeheader()
        writer_csv.writerows(mask_rows)
    records = []
    for record in collection["episodes"][:total]:
        kept = {key: record[key] for key in
                ("episode", "split", "cell", "npz", "success", "frames", "lift_m",
                 "place_xy_error_m", "start_xyz_m", "yaw_deg") if key in record}
        kept["trace"] = str((run / "traces" / f"episode_{record['episode']:04d}.npz").resolve())
        records.append(kept)
    method = ("Flash ALOHA operator_mask applied to the operator-present MuJoCo render"
              if transform is not None
              else "operator-group segmentation with operator-free MuJoCo render")
    mask_contract = (transform.contract() if transform is not None
                     else {"train": "operator hidden", "deployment": "operator hidden"})
    summary = {
        "method": method,
        "source_run": str(run), "source_dataset": str(run / "lerobot_v3"),
        "dataset": str(target), "repo_id": f"local/litearm_flash_red_cube_mujoco_{variant}",
        "mask_contract": mask_contract,
        "task": TASK, "fps": contract.fps, "image_size_wh": [rendered_width, rendered_height],
        "camera_keys": {"observation.images.wrist": wrist_camera,
                        "observation.images.front": front_camera},
        "operator_geom_ids": operator_ids, "operator_pixels_source": "Mjv segmentation render",
        "state_names": list(contract.state_names), "splits": splits,
        "total_episodes": total, "total_frames": int(writer.meta.total_frames),
        "episodes": records,
        "evidence": {"samples_csv": "operator_mask_samples.csv", "frames": len(mask_rows),
                     "episode_stats": episode_rows},
    }
    write_json(output / "collection.json", summary)
    write_json(target / "meta" / "masking.json", {key: value for key, value in summary.items()
                                                  if key not in ("episodes", "evidence")})
    write_json(target / "meta" / "occlusion_workflow.json", {
        "method": summary["method"], "source_dataset": summary["source_dataset"],
        "edited_rgb_frames": summary["total_frames"],
        "camera_keys": list(summary["camera_keys"]),
        "operator_pixels_source": summary["operator_pixels_source"],
        "mask_contract": mask_contract,
        "evidence": "operator_mask_samples.csv",
    })
    print(json.dumps({"dataset": str(target), "episodes": total,
                      "frames": int(writer.meta.total_frames)}, indent=2), flush=True)


def coverage(args: argparse.Namespace) -> None:
    """Measure operator coverage across phases without rewriting the dataset."""
    collection, contract, model, wrist_camera = load_scene(args.run.resolve(), args.arm_root)
    front_camera = collection["camera"]
    run = args.run.resolve()
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(f"choose a fresh output directory: {output}")
    output.mkdir(parents=True)
    operator_ids = np.flatnonzero(model.geom_group == OPERATOR_GROUP).tolist()
    rows = []
    with mujoco.Renderer(model, width=contract.width, height=contract.height) as renderer:
        replay = Replay(model, renderer)
        for episode in range(0, len(collection["episodes"]), max(1, len(collection["episodes"]) // args.episodes)):
            trace = np.load(run / "traces" / f"episode_{episode:04d}.npz")
            length = len(trace["state"])
            for row in np.linspace(0, length - 1, args.frames).astype(int):
                opening = float(trace["state"][row, 7]) / contract.gripper_span_rad
                replay.set_pose(trace["qpos"][row], opening)
                results = {}
                for camera, label in ((front_camera, "front"), (wrist_camera, "wrist")):
                    raw = replay.image(camera, operator=True)
                    clean = replay.image(camera, operator=False)
                    mask = operator_mask(replay, camera, operator_ids)
                    changed = np.abs(raw.astype(np.int16) - clean.astype(np.int16)).max(axis=2) > 0
                    results[label] = (raw, clean, mask, changed)
                    tag = f"ep{episode:03d}_f{row:03d}_{label}"
                    save_rgb(output / f"{tag}.png",
                             np.concatenate((raw, clean, np.repeat(
                                 (mask * 255).astype(np.uint8)[:, :, None], 3, axis=2)), axis=1))
                rows.append({
                    "episode": episode, "frame": int(row), "phase": str(trace["phase"][row]),
                    "opening_fraction": opening,
                    "front_operator_fraction": float(results["front"][2].mean()),
                    "wrist_operator_fraction": float(results["wrist"][2].mean()),
                    "front_changed_fraction": float(results["front"][3].mean()),
                    "wrist_changed_fraction": float(results["wrist"][3].mean()),
                })
    with (output / "coverage.csv").open("x", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    columns = [key for key in rows[0] if key.endswith("fraction")]
    summary = {"samples": len(rows), "episodes": sorted({row["episode"] for row in rows})}
    for column in columns:
        values = [row[column] for row in rows]
        summary[column] = {"mean": float(np.mean(values)), "min": float(np.min(values)),
                           "max": float(np.max(values))}
    write_json(output / "coverage_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build_parser = modes.add_parser("mujoco", help="rebuild a MuJoCo collection with the operator masked")
    build_parser.add_argument("--run", type=Path, required=True, help="a MuJoCo collection run directory")
    build_parser.add_argument("--out", type=Path, required=True, help="a fresh output directory")
    build_parser.add_argument("--arm-root", type=Path, required=True, help="the litearm-mujoco checkout")
    build_parser.add_argument("--limit", type=int, help="build only the first N episodes")
    build_parser.add_argument("--evidence-every", type=int, default=30,
                              help="save a comparison PNG every N frames")
    build_parser.add_argument("--evidence-max", type=int, default=200,
                              help="stop saving comparison PNGs after this many samples")
    build_parser.add_argument("--mask-config", type=Path,
                              help="apply this FlashTransform config instead of hiding the operator")
    build_parser.add_argument("--mask-strategy",
                              help="strategy name inside --mask-config")
    build_parser.add_argument("--mask-joint-unit", choices=("rad", "deg"), default="rad")
    coverage_parser = modes.add_parser("coverage", help="measure operator coverage across phases")
    coverage_parser.add_argument("--run", type=Path, required=True)
    coverage_parser.add_argument("--out", type=Path, required=True)
    coverage_parser.add_argument("--arm-root", type=Path, required=True)
    coverage_parser.add_argument("--episodes", type=int, default=6, help="number of sampled episodes")
    coverage_parser.add_argument("--frames", type=int, default=6, help="samples per episode")
    args = parser.parse_args()
    if (getattr(args, "mask_config", None) is None) != (getattr(args, "mask_strategy", None) is None):
        parser.error("--mask-config and --mask-strategy must be provided together")
    if args.mode == "coverage":
        coverage(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
