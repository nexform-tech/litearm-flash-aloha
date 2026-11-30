#!/usr/bin/env python3
"""Run a saved LeRobot policy from a recorded MuJoCo Bus Table layout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from threading import Event
from typing import Callable

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import mujoco
import numpy as np
import torch

from .._paths import ROOT
from ..collection.bus_table import ACTION_UNITS, STATE_UNITS, TASK
from ..control.action_chunks import ActionChunkScheduler
from ..control.bus_table import ARM_KD, ARM_KP, ITEMS
from ..simulation.bus_table import SpawnPose, build_scene_xml, reset_scene
from ..simulation.visibility import capture_option
from .chunk_inference import ChunkInference
from .deployment_trace import TraceRecorder, write_json
from .mujoco import load_policy
from .trace_viewer import serve_trace

STATE = "observation.state"
FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
CHANNEL_NAMES = [f"joint{index}.pos" for index in range(1, 8)] + ["gripper.pos"]


def read_start_positions(path: Path) -> dict[int, dict]:
    """Group the collection's per-object spawn rows by dataset episode."""
    episodes: dict[int, dict] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            episode = int(row["dataset_episode"])
            record = episodes.setdefault(episode, {
                "episode": episode, "seed": int(row["seed"]), "split": row["split"],
                "cell": row["cell"], "layout": {},
            })
            if row["object"] in record["layout"]:
                raise ValueError(f"episode {episode} repeats object {row['object']}")
            record["layout"][row["object"]] = {
                "pos_xy_m": [float(row["x_m"]), float(row["y_m"])],
                "yaw_deg": float(row["yaw_deg"]),
            }
    for episode, record in episodes.items():
        if set(record["layout"]) != set(ITEMS):
            raise ValueError(f"episode {episode} does not have one spawn pose per item")
    return episodes


def read_catalog(path: Path) -> dict[int, dict]:
    """Read layouts from the native Bus Table episode catalog."""
    episodes = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            number = row["dataset_episode"]
            if number in episodes or set(row["layout"]) != set(ITEMS):
                raise ValueError(f"invalid or repeated Bus Table layout for episode {number}")
            episodes[number] = {
                "episode": number, "seed": row["seed"], "split": row["split"], "cell": row["cell"],
                "layout": row["layout"], "layout_id": row.get("layout_id"),
            }
    return episodes


def select_episodes(episodes: dict[int, dict], selector: str, limit: int | None) -> list[dict]:
    """Accept a split name, ``all``, or an inclusive:exclusive dataset episode range."""
    ordered = [episodes[index] for index in sorted(episodes)]
    if selector == "all":
        chosen = ordered
    elif selector in ("train", "test"):
        chosen = [record for record in ordered if record["split"] == selector]
    else:
        try:
            begin, end = (int(value) for value in selector.split(":"))
        except ValueError as exc:
            raise ValueError("use train, test, all, or start:end dataset episodes") from exc
        chosen = [record for record in ordered if begin <= record["episode"] < end]
    if limit is not None:
        chosen = chosen[:limit]
    if not chosen:
        raise ValueError(f"selector {selector!r} matches no collected episode")
    return chosen


def basket_frame(model: mujoco.MjModel) -> tuple[int, np.ndarray, int]:
    """Return the basket body, its floor half-extents, and the floor geom id."""
    floor = model.geom("basket_floor").id
    body = int(model.geom_bodyid[floor])
    return body, model.geom(floor).size[:2].copy(), floor


def local_xy(model: mujoco.MjModel, data: mujoco.MjData, basket_body: int, body: int) -> np.ndarray:
    rotation = data.body(basket_body).xmat.reshape(3, 3)
    return rotation.T @ (data.body(body).xpos - data.body(basket_body).xpos)


def floor_supported(model: mujoco.MjModel, data: mujoco.MjData, floor: int) -> set[int]:
    """Bodies in contact with the basket floor at the current step."""
    bodies = set()
    for contact in data.contact:
        if contact.efc_address < 0:
            continue
        first, second = int(contact.geom1), int(contact.geom2)
        if floor not in (first, second):
            continue
        other = second if first == floor else first
        bodies.add(int(model.geom_bodyid[other]))
    return bodies


def object_state(model: mujoco.MjModel, data: mujoco.MjData, basket_body: int,
                 half: np.ndarray, floor: int, supported: set[int]) -> dict[str, dict]:
    report = {}
    for name in ITEMS:
        body = model.body(name).id
        xy = local_xy(model, data, basket_body, body)
        report[name] = {
            "body": int(body),
            "inside": bool(np.all(np.abs(xy[:2]) <= half)),
            "upright": bool(data.xmat[body, -1] > 0),
            "supported": bool(body in supported),
            "local_xy_m": xy[:2].tolist(),
            "xyz_m": data.body(body).xpos.tolist(),
        }
    return report


def apply_command(model: mujoco.MjModel, data: mujoco.MjData, previous: np.ndarray,
                  command: np.ndarray, substeps: int, fps: int, on_consumed=None) -> None:
    """Hold a 30 Hz target for one control period with the collection PD law.

    The collection's pilot ran this torque law at 1 kHz and the dataset samples
    the command at 30 Hz.  Interpolating from the previous to the new command
    across the physics substeps keeps the same command rate without a torque
    staircase.
    """
    desired_velocity = (command[:7] - previous[:7]) * fps
    for index in range(substeps):
        target = previous + (command - previous) * ((index + 1) / substeps)
        data.ctrl[:7] = np.clip(
            data.qfrc_bias[:7] + ARM_KP * (target[:7] - data.qpos[:7])
            + ARM_KD * (desired_velocity - data.qvel[:7]), -60, 60,
        )
        data.ctrl[7] = np.clip(100 * (target[7] - data.qpos[7]) - 2 * data.qvel[7], -1.5, 1.5)
        mujoco.mj_step(model, data)
        if index == 0 and on_consumed is not None:
            on_consumed()


def settled(history: list[dict], names, frames: int) -> bool:
    """Check bounded position and orientation drift over the last frames."""
    if len(history) < frames:
        return False
    window = history[-frames:]
    for name in names:
        poses = np.asarray([entry[name]["qpos"] for entry in window])
        if np.any(np.linalg.norm(poses[:, :3] - poses[0, :3], axis=1) >= 0.0005):
            return False
        if np.any(np.abs(np.sum(poses[:, 3:] * poses[0, 3:], axis=1)) <= math.cos(math.radians(0.5))):
            return False
    return True


def predict_chunk(policy_bundle, observations: dict) -> np.ndarray:
    from lerobot.policies.utils import prepare_observation_for_inference

    _, policy, pre, post, device = policy_bundle
    with torch.inference_mode():
        batch = prepare_observation_for_inference(observations, device, TASK, "litearm_grip_camera")
        result = post(policy.predict_action_chunk(pre(batch))).detach().float().cpu().numpy()
    if result.ndim != 3 or result.shape[0] != 1 or not result.shape[1] or result.shape[2] != len(CHANNEL_NAMES):
        raise ValueError(f"expected one full action chunk with shape [1, steps, 8], got {result.shape}")
    return result[0]


def sha256_file(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify_training_contract(args) -> Path:
    manifest = args.training_collection
    if manifest is None:
        config = json.loads((args.checkpoint / "train_config.json").read_text(encoding="utf-8"))
        source = Path(config["dataset"]["root"])
        manifest = source.parent / "collection.json" if source.name == "lerobot_v3" else source / "collection.json"
    collection = json.loads(manifest.read_text(encoding="utf-8"))
    if (collection.get("task"), collection.get("state_units"), collection.get("action_units")) != (
            TASK, STATE_UNITS, ACTION_UNITS):
        raise ValueError("checkpoint training collection must use the Bus Table task and rad/m action contract")
    if (collection.get("fps"), collection.get("image_size_wh")) != (args.fps, [args.width, args.height]):
        raise ValueError("rollout frame rate or image size differs from the training collection")
    info = manifest.parent / "lerobot_v3/meta/info.json"
    if info.is_file():
        features = json.loads(info.read_text(encoding="utf-8"))["features"]
        if any(features[key]["names"] != CHANNEL_NAMES for key in (STATE, "action")):
            raise ValueError("checkpoint training channels are out of Bus Table order")
    return manifest


def period_summary(loop_starts_ns: list[int], fps: int) -> dict:
    periods = np.diff(loop_starts_ns) / 1e6
    return {
        "samples": len(periods), "target_ms": 1000 / fps,
        "p50_ms": float(np.percentile(periods, 50)) if len(periods) else None,
        "p95_ms": float(np.percentile(periods, 95)) if len(periods) else None,
        "p99_ms": float(np.percentile(periods, 99)) if len(periods) else None,
        "max_ms": float(periods.max()) if len(periods) else None,
        "over_period": int(np.count_nonzero(periods > 1000 / fps)),
    }


def trace_metadata(args, cfg, scenario: dict, timestep: float, substeps: int) -> dict:
    return {
        "evidence_kind": "model_rollout", "scenario_name": "MuJoCo Bus Table", "scenario": scenario,
        "episode_id": str(scenario["episode"]), "backend": "mujoco", "policy": cfg.type,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": args.checkpoint_sha256,
        "scene_config_sha256": args.scene_config_sha256, "control_hz": args.fps,
        "physics_timestep_s": timestep, "physics_substeps_per_action": substeps,
        "execute_steps": args.n_action_steps, "lookahead_steps": args.lookahead_steps,
        "blend_steps": args.blend_steps,
        "inference_mode": args.inference_mode, "prefetch_lead_steps": args.prefetch_lead_steps,
        "channels": [
            {"name": name, "action_unit": action_unit, "state_unit": state_unit}
            for name, action_unit, state_unit in zip(CHANNEL_NAMES, ACTION_UNITS, STATE_UNITS, strict=True)
        ],
    }


def run_episode(args, episode: dict, policy_bundle, config: dict, *,
                trace_ready: Callable[[Path], None] | None = None) -> dict:
    cfg, policy, pre, post, device = policy_bundle
    xml, _ = build_scene_xml(config, args.asset_root, args.robot_xml, seed=episode["seed"])
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.global_.offwidth = max(args.width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(args.height, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    layout = {name: SpawnPose(tuple(pose["pos_xy_m"]), float(pose["yaw_deg"]))
              for name, pose in episode["layout"].items()}
    reset_scene(model, data, config, layout)

    substeps = round(1.0 / (args.fps * model.opt.timestep))
    if substeps < 1:
        raise ValueError("the physics timestep is longer than one control period")
    fps = args.fps
    basket_body, basket_half, floor = basket_frame(model)
    jaw_range = model.jnt_range[model.joint("grip_gripper_slide_joint_right").id]
    arm_low, arm_high = model.jnt_range[:7].T
    torch.manual_seed(args.seed + episode["episode"])
    np.random.seed(args.seed + episode["episode"])
    policy.reset()
    pre.reset()
    post.reset()

    scenario = {key: episode[key] for key in ("episode", "seed", "split", "cell")}
    scenario["layout_id"] = episode.get("layout_id")
    episode_id = str(episode["episode"])
    output = args.out / f"episode_{episode['episode']:04d}"
    output.mkdir()
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{args.width * 2}x{args.height}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output / "rollout.mp4")]
    option = capture_option(operator=False)
    window = max(2, math.ceil(0.12 * fps))
    history, states, predictions, executed, feedback, object_xyz = [], [], [], [], [], []
    loop_starts_ns, command_consumptions_ns, simulation_times = [], [], []
    asynchronous = args.inference_mode == "async"
    period_ns = round(1e9 / fps)
    next_tick_ns = None
    missed_ticks = 0
    stop_reason = "error"
    previous = np.r_[config["robot"]["home_q_rad"], float(config["robot"]["gripper_opening_m"])]
    schedule = ActionChunkScheduler(args.n_action_steps, args.lookahead_steps, args.blend_steps)
    wall_start, sim_start = time.perf_counter(), data.time

    with ExitStack() as stack:
        trace = None
        if args.trace:
            metadata = trace_metadata(args, cfg, scenario, float(model.opt.timestep), substeps)
            trace = stack.enter_context(TraceRecorder(output / "timeline", metadata))
            if trace_ready is not None:
                trace_ready(trace.directory)
        event_clock = trace.now_ns if trace is not None else time.monotonic_ns
        log = stack.enter_context((output / "encoder.log").open("x"))
        encoder = stack.enter_context(subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=log, start_new_session=True,
        ))
        renderer = stack.enter_context(mujoco.Renderer(model, args.height, args.width))
        inference = ChunkInference(
            lambda observations: predict_chunk(policy_bundle, observations), schedule,
            fps=fps, asynchronous=asynchronous, prefetch_lead_steps=args.prefetch_lead_steps,
            episode_id=episode_id, trace=trace,
        )
        if trace is not None:
            trace.record("episode_started", episode_id=episode_id, sim_time_s=float(data.time))
        try:
            for step in range(args.max_steps):
                loop_starts_ns.append(time.monotonic_ns())
                capture_ns = event_clock()
                state = data.qpos[:8].astype(np.float32)
                images = {}
                for camera in ("front", "wrist"):
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    images[camera] = renderer.render()
                if next_tick_ns is not None:
                    delay_ns = next_tick_ns - time.monotonic_ns()
                    if delay_ns > 0:
                        time.sleep(delay_ns / 1e9)

                observations = {STATE: state, FRONT: images["front"], WRIST: images["wrist"]}
                selected = inference.advance(step, capture_ns, float(data.time), observations)
                if selected is None:
                    stop_reason = "action_buffer_exhausted"
                    break
                target = selected.target
                applied = np.r_[np.clip(target[:7], arm_low, arm_high), np.clip(target[7], *jaw_range)]
                if next_tick_ns is None:
                    encoder.stdin.write(np.concatenate((images["front"], images["wrist"]), axis=1).tobytes())
                command_id = f"command-{step}"
                if trace is not None:
                    trace.record("command_dispatched", episode_id=episode_id, command_id=command_id,
                                 control_step=step, sim_time_s=float(data.time), prediction=target.tolist(),
                                 values=applied.tolist(), sources=[asdict(source) for source in selected.sources])

                def on_consumed():
                    command_consumptions_ns.append(time.monotonic_ns())
                    if trace is not None:
                        trace.record("command_consumed", episode_id=episode_id, command_id=command_id,
                                     sim_time_s=float(data.time))

                apply_command(model, data, previous, applied, substeps, fps, on_consumed)
                if next_tick_ns is not None:
                    consumed_ns = command_consumptions_ns[-1]
                    skipped = max(0, (consumed_ns - next_tick_ns) // period_ns)
                    if skipped:
                        missed_ticks += skipped
                        next_tick_ns = consumed_ns
                        if trace is not None:
                            trace.record("control_ticks_missed", episode_id=episode_id,
                                         control_step=step, skipped=int(skipped))
                    next_tick_ns += period_ns
                    encoder.stdin.write(np.concatenate((images["front"], images["wrist"]), axis=1).tobytes())
                elif asynchronous:
                    next_tick_ns = command_consumptions_ns[-1] + period_ns
                measured = data.qpos[:8].astype(np.float32)
                if trace is not None:
                    trace.record("feedback", episode_id=episode_id, command_id=command_id,
                                 control_step=step, sim_time_s=float(data.time),
                                 values=measured.tolist(), source="mujoco_qpos")
                states.append(state)
                predictions.append(target)
                executed.append(applied)
                feedback.append(measured)
                simulation_times.append(float(data.time))
                previous = applied
                qpos = {name: data.joint(f"{name}_free").qpos.copy() for name in ITEMS}
                history.append({name: {"qpos": qpos[name]} for name in ITEMS})
                supported = floor_supported(model, data, floor)
                final_report = object_state(model, data, basket_body, basket_half, floor, supported)
                object_xyz.append([final_report[name]["xyz_m"] for name in ITEMS])
                ready = all(final_report[name]["inside"] and final_report[name]["upright"]
                            and final_report[name]["supported"] for name in ITEMS)
                if ready and settled(history, ITEMS, window):
                    stop_reason = "basket_settled"
                    break
            else:
                stop_reason = "maximum_steps"
        except KeyboardInterrupt:
            stop_reason = "interrupted"
            raise
        finally:
            ended_ns = event_clock()
            try:
                inference.close()
                if trace is not None:
                    trace.record("episode_ended", t_ns=ended_ns, episode_id=episode_id, reason=stop_reason,
                                 control_step=len(executed), sim_time_s=float(data.time))
            finally:
                encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"FFmpeg failed. See {output / 'encoder.log'}")

    executed_array, predicted = np.asarray(executed), np.asarray(predictions)
    np.savez_compressed(
        output / "trace.npz", state=np.asarray(states), predicted_action=predicted, action=executed_array,
        feedback=np.asarray(feedback), simulation_time_s=np.asarray(simulation_times),
        object_xyz_m=np.asarray(object_xyz), loop_starts_ns=np.asarray(loop_starts_ns),
        command_consumptions_ns=np.asarray(command_consumptions_ns),
        query_steps=np.asarray(inference.query_steps), query_latency_ms=np.asarray(inference.inference_ms),
        capture_to_ready_ms=np.asarray(inference.capture_to_ready_ms),
        returned_chunk_lengths=np.asarray(inference.chunk_lengths),
        prefetch_steps=np.asarray(inference.prefetch_steps),
        execution_windows=np.asarray(inference.execution_windows),
    )
    placed = {name: bool(final_report[name]["inside"] and final_report[name]["upright"]
                        and final_report[name]["supported"]) for name in ITEMS}
    report = {
        "evidence_kind": f"{cfg.type}_closed_loop_mujoco_bus_table",
        "checkpoint": str(args.checkpoint), "model_sha256": args.checkpoint_sha256,
        "scene_config_sha256": args.scene_config_sha256,
        "source_dataset": str(args.catalog or args.start_positions), "scenario": scenario,
        "layout": episode["layout"], "camera_specs": {name: config["cameras"][name] for name in ("front", "wrist")},
        "device": str(device), "fps": fps, "physics_timestep_s": float(model.opt.timestep),
        "physics_substeps_per_action": substeps, "control_period_s": substeps * model.opt.timestep,
        "chunk_size": cfg.chunk_size, "execute_steps": args.n_action_steps,
        "lookahead_steps": args.lookahead_steps, "blend_steps": args.blend_steps,
        "steps": len(states), "queries": len(inference.query_steps),
        "inference_mode": args.inference_mode, "prefetch_lead_steps": args.prefetch_lead_steps,
        "effective_prefetch_steps": sorted(set(inference.prefetch_steps)),
        "effective_execution_windows": sorted(set(inference.execution_windows)),
        "returned_chunk_lengths": sorted(set(inference.chunk_lengths)),
        "tail_steps": inference.tail_steps, "buffer_underruns": inference.buffer_underruns,
        "rejected_results": inference.rejected_results, "missed_control_ticks": int(missed_ticks) if asynchronous else None,
        "control_loop_period_ms": period_summary(loop_starts_ns, fps),
        "command_period_ms": period_summary(command_consumptions_ns, fps),
        "video": "rollout.mp4",
        "timeline": "timeline" if args.trace else None,
        "simulated_seconds": float(data.time - sim_start), "wall_seconds": time.perf_counter() - wall_start,
        "query_latency_median_ms": float(np.median(inference.inference_ms)) if inference.inference_ms else None,
        "query_latency_p95_ms": float(np.percentile(inference.inference_ms, 95)) if inference.inference_ms else None,
        "capture_to_ready_p95_ms": float(np.percentile(inference.capture_to_ready_ms, 95)),
        "action_clipped_frames_per_axis": (np.abs(executed_array - predicted) > 1e-6).sum(axis=0).tolist(),
        "stop_reason": stop_reason, "success": stop_reason == "basket_settled", "objects_placed": placed,
        "placed_count": int(sum(placed.values())), "final_objects": final_report,
        "final_tool_xyz_m": data.site("tcp").xpos.tolist(),
    }
    write_json(output / "result.json", report)
    print(json.dumps({"episode": episode["episode"], "split": episode["split"],
                      "success": report["success"], "placed": report["placed_count"],
                      "steps": len(states), "stop": stop_reason}), flush=True)
    return report


def summarize(reports: list[dict], args, started: float) -> dict:
    successes = sum(report["success"] for report in reports)
    return {
        "evidence_kind": "bus_table_policy_deployment",
        "checkpoint": str(args.checkpoint.resolve()),
        "episode_selector": args.episodes, "episodes": len(reports),
        "successes": successes, "success_rate": successes / len(reports) if reports else 0.0,
        "per_object_placed": {name: sum(report["objects_placed"][name] for report in reports)
                              for name in ITEMS},
        "mean_steps": float(np.mean([report["steps"] for report in reports])) if reports else 0.0,
        "wall_seconds": time.perf_counter() - started,
        "device": str(reports[0]["device"]) if reports else None,
        "results": [{"episode": report["scenario"]["episode"], "success": report["success"],
                     "placed_count": report["placed_count"], "stop_reason": report["stop_reason"],
                     "steps": report["steps"]} for report in reports],
    }


def main(*, deployment: bool = False) -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="pretrained_model directory written by training")
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/bus_table_scene.json")
    parser.add_argument("--asset-root", type=Path,
                        default=ROOT / "data/bus_table_scene_20261127_rim/assets")
    parser.add_argument("--robot-xml", type=Path,
                        default=ROOT.parent / "litearm-vla-sim/isaac_usd/mjcf/litearm7_gripper.xml")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--catalog", type=Path, help="native meta/bus_table_episodes.jsonl")
    source.add_argument("--start-positions", type=Path, help="archived initial_positions.csv")
    parser.add_argument("--training-collection", type=Path, help="override the checkpoint training collection manifest")
    parser.add_argument("--trace", action="store_true", default=deployment,
                        help="record a deployment timeline alongside the rollout")
    parser.add_argument("--view", action=argparse.BooleanOptionalAction, default=deployment,
                        help="record and serve one episode on loopback until Ctrl+C")
    parser.add_argument("--view-port", type=int, help="viewer port (choose a free port by default)")
    parser.add_argument("--inference-mode", choices=("sync", "async"), default="async" if deployment else "sync",
                        help="run synchronously or prefetch chunks at the configured wall-clock rate (default: %(default)s)")
    parser.add_argument("--prefetch-lead-steps", type=int,
                        help="override the async prefetch lead estimated from measured end-to-end latency")
    parser.add_argument("--lookahead-steps", type=int, default=0)
    parser.add_argument("--blend-steps", type=int, default=0)
    parser.add_argument("--episodes", default="test",
                        help="train, test, all, or a start:end dataset episode range (default: %(default)s)")
    parser.add_argument("--limit", type=int, default=1 if deployment else None,
                        help="evaluate at most this many selected episodes (default: %(default)s)")
    parser.add_argument("--out", type=Path, required=not deployment,
                        help="fresh run directory" + (" (default: a new directory under data/)" if deployment else ""))
    parser.add_argument("--device", help="torch device; defaults to the checkpoint's device")
    parser.add_argument("--n-action-steps", type=int, default=16,
                        help="executed actions per query (default: %(default)s)")
    parser.add_argument("--max-steps", type=int, default=1500,
                        help="control steps before stopping at 30 fps (default: %(default)s)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=1125)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if min(args.max_steps, args.fps, args.n_action_steps, args.width, args.height) < 1:
        parser.error("step count, action window, frame rate and image dimensions must be positive")
    if args.prefetch_lead_steps is not None and (args.inference_mode != "async" or args.prefetch_lead_steps < 1):
        parser.error("--prefetch-lead-steps requires async inference and a positive step count")
    if args.view_port is not None and (not args.view or not 0 <= args.view_port <= 65535):
        parser.error("--view-port requires --view and a port in 0..65535")
    args.trace = args.trace or args.view
    try:
        ActionChunkScheduler(args.n_action_steps, args.lookahead_steps, args.blend_steps)
        args.checkpoint = args.checkpoint.resolve(strict=True)
        args.config = args.config.resolve(strict=True)
        args.asset_root = args.asset_root.resolve(strict=True)
        args.robot_xml = args.robot_xml.resolve(strict=True)
        verify_training_contract(args)
        if args.catalog:
            args.catalog = args.catalog.resolve(strict=True)
            episodes = read_catalog(args.catalog)
        else:
            args.start_positions = args.start_positions.resolve(strict=True)
            episodes = read_start_positions(args.start_positions)
        episodes = select_episodes(episodes, args.episodes, args.limit)
        if args.view and len(episodes) != 1:
            raise ValueError("--view follows one episode. Select one with --limit 1 or use --no-view for a batch")
        if shutil.which("ffmpeg") is None:
            raise ValueError("FFmpeg is required to save rollout.mp4 and must be on PATH")
        args.checkpoint_sha256 = sha256_file(args.checkpoint / "model.safetensors")
        args.scene_config_sha256 = sha256_file(args.config)
        config = json.loads(args.config.read_text(encoding="utf-8"))
        cfg, policy, pre, post, device = load_policy(args.checkpoint, args.device, None)
        if not 0 <= args.lookahead_steps < cfg.chunk_size:
            raise ValueError("lookahead must fit inside the configured chunk size")
        if getattr(cfg, "temporal_ensemble_coeff", None) is not None:
            raise ValueError("this runner requires explicit action chunk scheduling")
        for camera in (FRONT, WRIST):
            if tuple(cfg.input_features[camera].shape) != (3, args.height, args.width):
                raise ValueError(f"checkpoint camera shape for {camera} differs from the rollout")
        if tuple(cfg.input_features[STATE].shape) != (8,) or tuple(cfg.output_features["action"].shape) != (8,):
            raise ValueError("the checkpoint must consume and predict eight Bus Table channels")
        if args.out is None:
            data_root = ROOT / "data"
            data_root.mkdir(parents=True, exist_ok=True)
            args.out = Path(mkdtemp(prefix="bus_table_deploy_", dir=data_root))
        else:
            args.out = args.out.resolve()
            args.out.mkdir(parents=True, exist_ok=False)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    bundle = (cfg, policy, pre, post, device)
    show_paths = deployment or args.view
    if show_paths:
        print(f"Run directory: {args.out}", flush=True)
    print(f"{len(episodes)} episodes from {args.episodes!r} on {device}", flush=True)
    started, reports = time.perf_counter(), []
    with ExitStack() as viewers:
        viewer_url = None

        def start_viewer(directory: Path) -> None:
            nonlocal viewer_url
            viewer_url = viewers.enter_context(serve_trace(directory, args.view_port or 0))
            print(f"Trace viewer: {viewer_url}", flush=True)
            print(f"Trace directory: {directory}", flush=True)

        for episode in episodes:
            try:
                report = run_episode(args, episode, bundle, config, trace_ready=start_viewer if args.view else None)
            except KeyboardInterrupt:
                print(f"Rollout interrupted. Run directory: {args.out}", flush=True)
                raise SystemExit(130) from None
            except Exception as error:  # keep the batch, record the failure
                print(json.dumps({"episode": episode["episode"], "error": str(error)}), flush=True)
                report = {"success": False, "objects_placed": {name: False for name in ITEMS},
                          "placed_count": 0, "steps": 0, "stop_reason": "error",
                          "scenario": {"episode": episode["episode"]}, "device": str(device)}
            reports.append(report)
            if show_paths and report.get("video"):
                episode_dir = args.out / f"episode_{episode['episode']:04d}"
                print(f"Video saved: {episode_dir / report['video']}", flush=True)

        summary_path = args.out / "summary.json"
        summary = summarize(reports, args, started)
        write_json(summary_path, summary)
        print(json.dumps(summary, indent=2), flush=True)
        if show_paths:
            print(f"Run summary: {summary_path}", flush=True)
        if viewer_url is not None:
            print(f"Viewer ready for replay at {viewer_url}. Press Ctrl+C to close it.", flush=True)
            try:
                Event().wait()
            except KeyboardInterrupt:
                pass
    if any(report["stop_reason"] in ("error", "action_buffer_exhausted") for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
