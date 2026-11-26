#!/usr/bin/env python3
"""Run a saved LeRobot policy in the MuJoCo LiteArm scene and score placement.

The deployment scene reuses the collection manifest (object start, camera
preset, physics cadence) and can hide the simulated operator, which is the
operator-free variant used for the mask ablation.  The script supports ACT and
SmolVLA checkpoints and evaluates one or more episode start positions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_flash_aloha_sim as collector  # noqa: E402
from eval_act_mujoco import RolloutConfig, load_scene, placement  # noqa: E402

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
STATE = "observation.state"


def parse_range(value: str) -> list[int]:
    try:
        begin, end = value.split(":")
        begin, end = int(begin), int(end)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use a start:end episode range") from exc
    if begin < 0 or end <= begin:
        raise argparse.ArgumentTypeError("episode range must be non-negative and increasing")
    return list(range(begin, end))


def load_policy(checkpoint: Path, device: str | None, n_action_steps: int | None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    chosen = torch.device(device or cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg.device = str(chosen)
    if n_action_steps is not None:
        if not 1 <= n_action_steps <= cfg.chunk_size:
            raise ValueError(f"n_action_steps must be within 1..{cfg.chunk_size}")
        cfg.n_action_steps = n_action_steps
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(checkpoint, config=cfg, local_files_only=True).to(chosen).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": str(chosen)}},
    )
    return cfg, policy, pre, post, chosen


def camera_role(key: str) -> str | None:
    name = key.lower()
    if "front" in name or name.endswith("camera1"):
        return "front"
    if "wrist" in name or name.endswith("camera2"):
        return "wrist"
    return None


def run_episode(args, collection, episode, policy_bundle, settings, transform) -> dict:
    from lerobot.utils.control_utils import predict_action

    cfg, policy, pre, post, device = policy_bundle
    if cfg.output_features["action"].shape != (8,):
        raise ValueError("the checkpoint must predict eight LiteArm actions")
    state_shape = tuple(cfg.input_features[STATE].shape)
    if state_shape != (8,):
        raise ValueError(f"the checkpoint must consume eight state values, got {state_shape}")
    image_keys = [key for key in cfg.input_features if camera_role(key) is not None]
    if len(image_keys) != 2:
        raise ValueError(f"the checkpoint must consume two cameras, got {image_keys}")

    # Reuse the ACT loader signature so both evaluators share one scene setup.
    args.episode = episode
    contract, sim = load_scene(args, collection, episode)
    from litearm_vla_sim.scene import CAM_WRIST

    # SmolVLA samples flow-matching noise from the global RNG.  Seeding per
    # episode gives every policy the same noise sequence on the same start.
    torch.manual_seed(args.seed + episode["episode"])
    np.random.seed(args.seed + episode["episode"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + episode["episode"])
    policy.reset()
    pre.reset()

    camera_shape = (3, contract.height, contract.width)
    model, fps, jaw_span = sim.model, contract.fps, contract.gripper_span_rad
    arm_low, arm_high = model.jnt_range[:7].T
    output = args.out / f"episode_{episode['episode']:04d}"
    output.mkdir(parents=True)
    video = output / "rollout.mp4"
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{contract.width * 2}x{contract.height}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
    states, predictions, commands, tool_positions = [], [], [], []
    object_positions = [sim.object_position()]
    queries, latency_ms = [], []
    wall_start, sim_start = time.perf_counter(), sim.data.time
    stop_reason = "maximum_steps"
    operator = args.operator == "rear"
    with (output / "encoder.log").open("x") as log, subprocess.Popen(
        command, stdin=subprocess.PIPE, stderr=log,
    ) as encoder, mujoco.Renderer(model, width=contract.width, height=contract.height) as renderer:
        render = collector.Replay(model, renderer)
        try:
            for step in range(settings.max_steps):
                q, openness, _, _ = sim.read()
                state = np.r_[q, openness * jaw_span].astype(np.float32)
                render.set_pose(sim.data.qpos, openness)
                front = render.image(collection["camera"], operator=operator)
                wrist = render.image(CAM_WRIST, operator=operator)
                images = {FRONT: front, WRIST: wrist}
                if transform is not None:
                    images = transform(images, state)
                observations = {STATE: state}
                for key in image_keys:
                    observations[key] = images[FRONT] if camera_role(key) == "front" else images[WRIST]
                start = time.perf_counter()
                action = predict_action(observations, policy, device, pre, post, use_amp=False,
                                        task=collection["task"], robot_type="litearm_grip_camera")
                target = action.detach().cpu().numpy().reshape(-1)
                if target.shape != (8,) or not np.isfinite(target).all():
                    raise ValueError(f"{cfg.type} returned an invalid action at frame {step}")
                if step % max(1, getattr(policy.config, "n_action_steps", 1)) == 0:
                    queries.append(step)
                    latency_ms.append((time.perf_counter() - start) * 1000)
                arm_target = np.clip(target[:7], arm_low, arm_high)
                opening_rad = float(np.clip(target[7], 0.0, jaw_span))
                states.append(state)
                predictions.append(target.copy())
                commands.append(np.r_[arm_target, opening_rad])
                encoder.stdin.write(np.concatenate((front, wrist), axis=1).tobytes())
                sim.command(arm_target, openness=opening_rad / jaw_span)
                for _ in range(collector.SUBSTEPS):
                    sim._step_once()
                object_positions.append(sim.object_position())
                tool_xyz = sim.data.body("grip_base_link").xpos.copy()
                tool_positions.append(tool_xyz)
                _, actual_open, _, _ = sim.read()
                quality = placement(sim, object_positions, settings)
                if (quality["success"] and tool_xyz[2] >= settings.retreat_z_m
                        and actual_open >= settings.retreat_open_fraction):
                    stop_reason = "stable_placement_and_retreat"
                    break
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"FFmpeg failed. See {output / 'encoder.log'}")
    executed, predicted = np.asarray(commands), np.asarray(predictions)
    np.savez_compressed(output / "rollout.npz", state=states, predicted_action=predicted, action=executed,
                        object_xyz_m=object_positions, tool_xyz_m=tool_positions,
                        query_steps=queries, query_latency_ms=latency_ms)
    report = {
        "evidence_kind": f"{cfg.type}_closed_loop_mujoco",
        "checkpoint": str(args.checkpoint.resolve()),
        "model_sha256": hashlib.sha256((args.checkpoint / "model.safetensors").read_bytes()).hexdigest(),
        "collection": str(args.collection.resolve()),
        "scenario": {key: episode[key] for key in ("episode", "split", "cell", "start_xyz_m", "yaw_deg")},
        "camera": collection["camera"], "camera_spec": collection["camera_spec"],
        "operator": "rear" if operator else None,
        "device": str(device), "fps": fps, "physics_substeps_per_action": collector.SUBSTEPS,
        "chunk_size": cfg.chunk_size, "n_action_steps": cfg.n_action_steps,
        "rollout_config": asdict(settings), "steps": len(states), "queries": len(queries),
        "simulated_seconds": sim.data.time - sim_start, "wall_seconds": time.perf_counter() - wall_start,
        "query_latency_median_ms": float(np.median(latency_ms)) if latency_ms else None,
        "query_latency_p95_ms": float(np.percentile(latency_ms, 95)) if latency_ms else None,
        "action_clipped_frames_per_axis": (np.abs(executed - predicted) > 1e-6).sum(axis=0).tolist(),
        "terminal_tool_z_m": float(tool_positions[-1][2]), "stop_reason": stop_reason, **quality,
    }
    with (output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"episode": episode["episode"], "success": report["success"],
                      "stop_reason": stop_reason, "steps": len(states)}), flush=True)
    return report


def main() -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=parse_range, required=True,
                        help="start:end episode range from the collection manifest")
    parser.add_argument("--out", type=Path, required=True, help="fresh rollout directory")
    parser.add_argument("--config", type=Path, default=collector.ROOT / "configs/act_mujoco_rollout.json")
    parser.add_argument("--sim-root", type=Path, default=collector.SIM_PROJECT)
    parser.add_argument("--arm-root", type=Path, required=True)
    parser.add_argument("--gripper-root", type=Path)
    parser.add_argument("--reference-contract", type=Path)
    parser.add_argument("--device", help="cpu or cuda; defaults to the checkpoint configuration")
    parser.add_argument("--operator", choices=("auto", "rear", "none"), default="none",
                        help="deployment scene operator; none renders the operator-free scene")
    parser.add_argument("--n-action-steps", type=int,
                        help="override how many queued actions execute before the next policy query")
    parser.add_argument("--seed", type=int, default=1125, help="base seed; episode i uses seed + i")
    parser.add_argument("--mask-config", type=Path, help="FlashTransform YAML for the deployment mask")
    parser.add_argument("--mask-strategy", help="strategy name inside --mask-config")
    parser.add_argument("--mask-joint-unit", choices=("rad", "deg"), default="rad")
    args = parser.parse_args()
    if (args.mask_config is None) != (args.mask_strategy is None):
        parser.error("--mask-config and --mask-strategy must be provided together")
    collection = json.loads(args.collection.read_text(encoding="utf-8"))
    if collection["evidence_kind"] != "mujoco_scripted_physics":
        raise ValueError("expected a MuJoCo collection manifest")
    if any(not 0 <= index < len(collection["episodes"]) for index in args.episodes):
        raise ValueError("episode range is outside the collection")
    if args.operator == "auto":
        args.operator = collection["operator"]
    settings = RolloutConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=False)
    bundle = load_policy(args.checkpoint, args.device, args.n_action_steps)
    settings.validate(bundle[0].chunk_size)
    transform = None
    if args.mask_config is not None:
        sys.path.insert(0, str(collector.ROOT / "src"))
        from occlusion_masking.lerobot_workflow import FlashTransform

        width, height = collection["image_size_wh"]
        names = collection.get("state_names") or [f"joint{i}.pos" for i in range(1, 8)] + ["gripper.pos"]
        transform = FlashTransform(
            args.mask_config.resolve(), args.mask_strategy,
            {FRONT: (width, height), WRIST: (width, height)}, names, args.mask_joint_unit,
        )
    results = []
    for index in args.episodes:
        episode = collection["episodes"][index]
        if episode["episode"] != index:
            raise ValueError("episode index disagrees with the collection order")
        results.append(run_episode(args, collection, episode, bundle, settings, transform))
    summary = {
        "checkpoint": str(args.checkpoint.resolve()), "collection": str(args.collection.resolve()),
        "operator": args.operator, "episodes": args.episodes,
        "mask": transform.contract() if transform is not None else None,
        "successes": int(sum(result["success"] for result in results)),
        "rollouts": len(results),
        "success_rate": float(np.mean([result["success"] for result in results])),
        "lift_m_mean": float(np.mean([result["lift_m"] for result in results])),
        "place_xy_error_m_mean": float(np.mean([result["place_xy_error_m"] for result in results])),
        "steps_mean": float(np.mean([result["steps"] for result in results])),
        "per_episode": [{key: result[key] for key in ("scenario", "success", "stop_reason", "steps",
                                                      "lift_m", "place_xy_error_m", "final_cube_drift_m")}
                        for result in results],
    }
    with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
