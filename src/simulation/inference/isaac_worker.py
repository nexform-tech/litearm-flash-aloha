"""Run a served policy in the operator-free Isaac Sim scene and score placement.

The Isaac Sim Python renders the archived camera preset and steps PhysX; the
policy runs in the project environment behind a small TCP server
(``scripts/serve_policy_tcp.py``).  The operator proxy is hidden, so the scene
keeps every collection parameter except the human hand.

    ~/isaacsim/python.sh --no-ros-env isaac/eval_policy.py \
      --usd ../litearm-vla-sim/isaac_usd/litearm7_pick_place.usd \
      --plans data/runs/bulk_20261125.ly90eZgy/isaac_plans \
      --collection <manifest.json> --episodes 64:70 --out <fresh-dir> \
      --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import io
import json
import socket
import struct
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from ..isaac.build_dataset import GRIP, GRIP_CLOSED, ROBOT, app, prims, rep
from ..isaac.pick_place_scene import (
    CUBE,
    JAW_DRIVE_DAMPING_N_S_PER_M,
    PHYSICS_FPS,
    pull_image,
    setup_stage,
)
from isaacsim.core.simulation_manager import SimulationManager

FRONT = "front"
WRIST = "wrist"
TASK = "Pick up the small red cube and place it on the green plate."
PLATE_XY = np.array([0.30, 0.15])
PLATE_Z = 0.160


def parse_range(value: str) -> list[int]:
    begin, end = (int(part) for part in value.split(":"))
    if begin < 0 or end <= begin:
        raise argparse.ArgumentTypeError("use a start:end range")
    return list(range(begin, end))


def recv_exact(connection: socket.socket, count: int) -> bytes:
    chunks = []
    while count:
        chunk = connection.recv(count)
        if not chunk:
            raise ConnectionError("policy server closed the connection")
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def recv_arrays(connection: socket.socket) -> dict:
    (length,) = struct.unpack(">I", recv_exact(connection, 4))
    payload = recv_exact(connection, length)
    with np.load(io.BytesIO(payload)) as data:
        return {key: data[key] for key in data.files}


def request_infer(connection: socket.socket, state: np.ndarray, front: np.ndarray,
                  wrist: np.ndarray) -> np.ndarray:
    buffer = io.BytesIO()
    np.savez(buffer, state=state.astype(np.float32), front=front, wrist=wrist,
             task=np.array(TASK))
    payload = buffer.getvalue()
    connection.sendall(b"\x02" + struct.pack(">I", len(payload)) + payload)
    return recv_arrays(connection)["actions"]


def request_reset(connection: socket.socket, seed: int) -> None:
    connection.sendall(b"\x01" + struct.pack(">q", seed))
    recv_arrays(connection)


def reset_episode(robot, cube, reset, initial) -> np.ndarray:
    x, y, z, yaw = reset
    joints = np.r_[initial, 0.0, 0.0]
    robot.set_dof_positions(joints)
    robot.set_dof_velocities(np.zeros(9))
    robot.set_dof_position_targets(joints)
    angle = np.deg2rad(yaw) / 2
    cube.set_world_poses(positions=[x, y, z],
                         orientations=[np.cos(angle), 0.0, 0.0, np.sin(angle)])
    cube.set_velocities(linear_velocities=[0, 0, 0], angular_velocities=[0, 0, 0])
    fabric = SimulationManager.is_fabric_enabled()
    SimulationManager.step(steps=36, update_fabric=fabric)
    return cube.get_world_poses()[0].numpy()[0].copy()


def score(before: np.ndarray, positions: list[np.ndarray]) -> dict:
    poses = np.asarray(positions)
    end = poses[-1]
    lift = float(poses[:, 2].max() - before[2])
    drift = float(np.linalg.norm(poses[-15:] - end, axis=1).max())
    xy = float(np.linalg.norm(end[:2] - PLATE_XY))
    z = float(abs(end[2] - PLATE_Z))
    success = lift >= 0.025 and drift < 0.004 and xy < 0.045 and z < 0.0035
    return {"success": bool(success), "lift_m": lift, "final_cube_drift_m": drift,
            "place_xy_error_m": xy, "place_z_error_m": z, "final_cube_xyz_m": end.tolist()}


def run_episode(args, robot, cube, grip, sensors, operator, plan, collection, index,
                connection) -> dict:
    episode = collection["episodes"][index]
    stored = np.load(args.plans / f"episode_{index:04d}.npz")
    reset = np.r_[episode["start_xyz_m"], episode["yaw_deg"]]
    initial = stored["initial"]
    episode_started = time.perf_counter()
    output = args.out / f"episode_{index:04d}"
    output.mkdir(parents=True)
    width, height = plan["frame_size_wh"]
    fps = plan["fps"]
    gripper_span = plan["gripper_span_rad"]
    before = reset_episode(robot, cube, reset, initial)
    request_reset(connection, args.seed + index)
    video = output / "rollout.mp4"
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width * 2}x{height}", "-r", str(fps), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
    states, actions, positions, tools, latencies = [], [], [before], [], []
    query_steps = []
    chunk = None
    success = False
    stop_reason = "maximum_steps"
    operator.set_visible(False)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=(output / "encoder.log").open("w")) as encoder:
        try:
            for step in range(args.max_steps):
                actual = robot.get_dof_positions().numpy()[0].copy()
                jaw = 1 - actual[7:9] / GRIP_CLOSED
                openness = float(np.clip(jaw.mean(), 0.0, 1.0))
                state = np.r_[actual[:7], openness * gripper_span].astype(np.float32)
                rep.orchestrator.step(delta_time=0.0, rt_subframes=1, pause_timeline=False)
                front = pull_image(sensors[FRONT], width, height)
                wrist = pull_image(sensors[WRIST], width, height)
                encoder.stdin.write(np.concatenate((front, wrist), axis=1).tobytes())
                if step % args.n_action_steps == 0:
                    start = time.perf_counter()
                    chunk = request_infer(connection, state, front, wrist)
                    latencies.append((time.perf_counter() - start) * 1000)
                    query_steps.append(step)
                    if chunk.ndim != 2 or chunk.shape[1] != 8 or not np.isfinite(chunk).all():
                        raise ValueError(f"policy returned an invalid chunk {chunk.shape}")
                target = chunk[step % args.n_action_steps]
                closing = GRIP_CLOSED * (1 - float(target[7]) / gripper_span)
                robot.set_dof_position_targets(np.r_[target[:7], closing, closing])
                SimulationManager.step(steps=PHYSICS_FPS // fps,
                                       update_fabric=SimulationManager.is_fabric_enabled())
                position, _ = cube.get_world_poses()
                positions.append(position.numpy()[0].copy())
                tools.append(grip.get_world_poses()[0].numpy()[0].copy())
                states.append(state)
                actions.append(target.copy())
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed, see {output / 'encoder.log'}")
    operator.set_visible(True)
    result = score(before, positions[1:])
    np.savez_compressed(output / "rollout.npz", state=np.asarray(states),
                        action=np.asarray(actions), object_xyz_m=np.asarray(positions[1:]),
                        tool_xyz_m=np.asarray(tools), query_steps=query_steps,
                        query_latency_ms=latencies, before=before)
    report = {
        "evidence_kind": "policy_closed_loop_isaac",
        "collection": str(args.collection.resolve()), "plans": str(args.plans.resolve()),
        "scenario": {key: episode[key] for key in ("episode", "split", "cell", "start_xyz_m", "yaw_deg")},
        "operator": None, "fps": fps, "physics_fps": PHYSICS_FPS,
        "n_action_steps": args.n_action_steps, "steps": len(states),
        "queries": len(query_steps), "wall_seconds": time.perf_counter() - episode_started,
        "query_latency_median_ms": float(np.median(latencies)) if latencies else None,
        "stop_reason": stop_reason, **result,
    }
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"episode": index, "success": report["success"],
                      "lift_m": report["lift_m"], "steps": report["steps"]}), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--episodes", type=parse_range, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--n-action-steps", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=1125)
    args = parser.parse_args()
    args.started = time.perf_counter()
    plan = json.loads((args.plans / "plans.json").read_text())
    collection = json.loads(args.collection.read_text())
    if collection.get("operator") not in (None, "none"):
        raise ValueError("the deployment manifest must describe the operator-free scene")
    args.out.mkdir(parents=True, exist_ok=True)
    stage, paths, sensors, operator = setup_stage(plan, False, args.usd.expanduser().resolve(), False)
    robot, cube, grip = (prims.Articulation(ROBOT), prims.RigidPrim(CUBE), prims.RigidPrim(GRIP))
    if "preclose_opening" in plan:
        robot.set_dof_gains(dampings=JAW_DRIVE_DAMPING_N_S_PER_M, dof_indices=[7, 8],
                            update_default_gains=False)
    with socket.create_connection((args.host, args.port), timeout=120) as connection:
        results = [run_episode(args, robot, cube, grip, sensors, operator, plan, collection,
                               index, connection) for index in args.episodes]
        connection.sendall(b"\x03")
    summary = {
        "collection": str(args.collection.resolve()), "operator": None,
        "episodes": args.episodes, "rollouts": len(results),
        "successes": int(sum(result["success"] for result in results)),
        "success_rate": float(np.mean([result["success"] for result in results])),
        "lift_m_mean": float(np.mean([result["lift_m"] for result in results])),
        "place_xy_error_m_mean": float(np.mean([result["place_xy_error_m"] for result in results])),
        "steps_mean": float(np.mean([result["steps"] for result in results])),
        "per_episode": [{key: result[key] for key in
                         ("scenario", "success", "stop_reason", "steps", "lift_m",
                          "place_xy_error_m", "final_cube_drift_m")} for result in results],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
