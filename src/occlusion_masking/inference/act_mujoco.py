#!/usr/bin/env python3
"""Load a LeRobot ACT checkpoint and run a live LiteArm MuJoCo episode."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import mujoco
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.control_utils import predict_action

from .._paths import ROOT
from ..simulation import mujoco as mujoco_scene
from .mujoco_rollout import RolloutConfig, load_scene, placement

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
STATE = "observation.state"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="LeRobot pretrained_model directory")
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh rollout directory")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/act_mujoco_rollout.json")
    parser.add_argument("--sim-root", type=Path, default=mujoco_scene.SIM_PROJECT)
    parser.add_argument("--arm-root", type=Path, required=True)
    parser.add_argument("--gripper-root", type=Path)
    parser.add_argument("--reference-contract", type=Path)
    parser.add_argument("--device", help="use cpu or cuda, default to the loaded configuration")
    parser.add_argument("--execute-steps", type=int, help="override deployment action execution length")
    args = parser.parse_args()

    collection = json.loads(args.collection.read_text(encoding="utf-8"))
    if collection["evidence_kind"] != "mujoco_scripted_physics" or collection["operator"] not in {"rear", "none"}:
        raise ValueError("expected a MuJoCo collection manifest and a supported operator view")
    if not 0 <= args.episode < len(collection["episodes"]):
        raise ValueError("episode index is outside the collection")
    episode = collection["episodes"][args.episode]
    if episode["episode"] != args.episode:
        raise ValueError("episode index disagrees with the collection order")
    settings = RolloutConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    if args.execute_steps is not None:
        settings = replace(settings, execute_steps=args.execute_steps)

    checkpoint = args.checkpoint.resolve()
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if not isinstance(cfg, ACTConfig):
        raise ValueError(f"expected an ACT checkpoint, got {cfg.type}")
    settings.validate(cfg.chunk_size)
    if cfg.temporal_ensemble_coeff is not None and settings.execute_steps != 1:
        raise ValueError("ACT temporal ensembling requires one executed step per query")
    cfg.n_action_steps = settings.execute_steps
    device = torch.device(args.device or cfg.device)
    cfg.device = str(device)
    policy = ACTPolicy.from_pretrained(checkpoint, config=cfg, local_files_only=True).to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    policy.reset()
    pre.reset()

    contract, sim = load_scene(args, collection, episode)
    from litearm_vla_sim.scene import CAM_WRIST

    camera_shape = (3, contract.height, contract.width)
    input_shapes = {key: tuple(feature.shape) for key, feature in cfg.input_features.items()}
    if input_shapes != {STATE: (8,), FRONT: camera_shape, WRIST: camera_shape} or cfg.output_features["action"].shape != (8,):
        raise ValueError("the checkpoint must consume seven joints, gripper opening and the two collection cameras")
    model, fps, jaw_span = sim.model, contract.fps, contract.gripper_span_rad
    arm_low, arm_high = model.jnt_range[:7].T
    args.out.mkdir(parents=True, exist_ok=False)
    video = args.out / "act_rollout.mp4"
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{contract.width * 2}x{contract.height}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
    states, predictions, commands, tool_positions = [], [], [], []
    object_positions = [sim.object_position()]
    queries, latency_ms = [], []
    wall_start, sim_start = time.perf_counter(), sim.data.time
    stop_reason = "maximum_steps"
    operator = collection["operator"] == "rear"
    with (args.out / "encoder.log").open("x") as log, subprocess.Popen(
        command, stdin=subprocess.PIPE, stderr=log,
    ) as writer, mujoco.Renderer(model, width=contract.width, height=contract.height) as renderer:
        render = mujoco_scene.Replay(model, renderer)
        try:
            for step in range(settings.max_steps):
                q, openness, _, _ = sim.read()
                state = np.r_[q, openness * jaw_span].astype(np.float32)
                render.set_pose(sim.data.qpos, openness)
                front = render.image(collection["camera"], operator=operator)
                wrist = render.image(CAM_WRIST, operator=operator)
                observations = {STATE: state, FRONT: front, WRIST: wrist}

                start = time.perf_counter()
                action = predict_action(observations, policy, device, pre, post, use_amp=False,
                                        task=collection["task"], robot_type="litearm_grip_camera")
                target = action.detach().cpu().numpy().reshape(-1)
                if target.shape != (8,) or not np.isfinite(target).all():
                    raise ValueError(f"ACT returned an invalid action at frame {step}")
                if step % settings.execute_steps == 0:
                    queries.append(step)
                    latency_ms.append((time.perf_counter() - start) * 1000)
                arm_target = np.clip(target[:7], arm_low, arm_high)
                opening_rad = float(np.clip(target[7], 0.0, jaw_span))
                states.append(state)
                predictions.append(target.copy())
                commands.append(np.r_[arm_target, opening_rad])
                writer.stdin.write(np.concatenate((front, wrist), axis=1).tobytes())

                sim.command(arm_target, openness=opening_rad / jaw_span)
                for _ in range(mujoco_scene.SUBSTEPS):
                    sim._step_once()
                object_positions.append(sim.object_position())
                tool_xyz = sim.data.body("grip_base_link").xpos.copy()
                tool_positions.append(tool_xyz)
                _, actual_open, _, _ = sim.read()
                quality = placement(sim, object_positions, settings)
                if quality["success"] and tool_xyz[2] >= settings.retreat_z_m and actual_open >= settings.retreat_open_fraction:
                    stop_reason = "stable_placement_and_retreat"
                    break
        finally:
            writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError(f"FFmpeg failed. See {args.out / 'encoder.log'}")

    executed, predicted = np.asarray(commands), np.asarray(predictions)
    np.savez_compressed(args.out / "act_rollout.npz", state=states, predicted_action=predicted, action=executed,
                        object_xyz_m=object_positions, tool_xyz_m=tool_positions,
                        query_steps=queries, query_latency_ms=latency_ms)
    report = {
        "evidence_kind": "act_closed_loop_mujoco", "checkpoint": str(checkpoint),
        "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(), "collection": str(args.collection.resolve()),
        "scenario": {key: episode[key] for key in ("episode", "split", "cell", "start_xyz_m", "yaw_deg")},
        "camera": collection["camera"], "camera_spec": collection["camera_spec"], "operator": collection["operator"],
        "device": str(device), "fps": fps, "physics_substeps_per_action": mujoco_scene.SUBSTEPS,
        "chunk_size": cfg.chunk_size, "rollout_config": asdict(settings), "steps": len(states), "queries": len(queries),
        "simulated_seconds": sim.data.time - sim_start, "wall_seconds": time.perf_counter() - wall_start,
        "query_latency_median_ms": float(np.median(latency_ms)), "query_latency_p95_ms": float(np.percentile(latency_ms, 95)),
        "action_clipped_frames_per_axis": (np.abs(executed - predicted) > 1e-6).sum(axis=0).tolist(),
        "terminal_tool_z_m": float(tool_positions[-1][2]), "stop_reason": stop_reason, **quality,
    }
    with (args.out / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
