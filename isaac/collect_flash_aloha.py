"""Execute scripted LiteArm targets in PhysX and capture synchronized RTX video."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import traceback
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from build_dataset import GRIP, GRIP_CLOSED, ROBOT, USD, app, camera_intrinsics, prims, rep, usd_world
import cv2
import numpy as np
from isaacsim.core.simulation_manager import SimulationManager
from pick_place_scene import CUBE, FINGERS, JAW_DRIVE_DAMPING_N_S_PER_M, PHYSICS_FPS, pull_image, setup_stage

from occlusion_masking.control.isaac import CONTACT_MIN_N, GATE_STABLE_FRAMES, GATE_TIMEOUT_S, gripper_gate_ready
from occlusion_masking.control.trajectory import APPROACH_PHASES, grasp_contact_checks
from occlusion_masking.simulation.hand import HAND_PROFILE

VISUAL_PHASES = ("hover", "descend", "close", "hold", "carry", "open", "retreat", "home")


def write_json(path: Path, value) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


@contextmanager
def video_writers(output, width, height, fps, enabled):
    processes = {}
    try:
        for name in (("wrist", "front") if enabled else ()):
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-n", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
                       "-i", "pipe:0", "-an", "-c:v", "ffv1", "-pix_fmt", "bgr0", "-threads", "2",
                       "-filter_threads", "1", str(output / f"{name}.mkv")]
            processes[name] = subprocess.Popen(command, stdin=subprocess.PIPE)
        yield {name: process.stdin for name, process in processes.items()}
    finally:
        for process in processes.values():
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        results = {name: process.wait() for name, process in processes.items()}
        if any(results.values()):
            raise RuntimeError(f"FFmpeg could not write synchronized videos: {results}")


def classify_path(before, poses, end, phases, approach_phases=("settle",)) -> dict:
    baseline = float(np.linalg.norm(poses[np.isin(phases, approach_phases), :3] - before, axis=1).max())
    lift = float(poses[:, 2].max() - before[2])
    drift = float(np.linalg.norm(poses[-15:, :3] - end, axis=1).max())
    xy = float(np.linalg.norm(end[:2] - [0.30, 0.15]))
    z = float(abs(end[2] - 0.160))
    return {"success": bool(baseline < .003 and lift >= .025 and drift < .004 and xy < .045 and z < .0035),
            "pre_grasp_m": baseline, "lift_m": lift, "final_drift_m": drift, "place_xy_error_m": xy,
            "place_z_error_m": z, "final_xyz_m": end.tolist(), "frames": len(poses)}


def capture_probe(sensors, out, episode, phase, operator, resolution):
    width, height = resolution
    records = []
    for tag in ("operator", "clean"):
        operator.set_visible(tag == "operator")
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1, pause_timeline=False)
        for name, sensor in sensors.items():
            rgb = pull_image(sensor, width, height)
            segments, labels = sensor.get_data("semantic_segmentation")
            segments = segments.numpy().reshape(height, width)
            classes = {}
            for key, value in labels["idToLabels"].items():
                name_in_usd = value.get("class", "unknown")
                classes[name_in_usd] = classes.get(name_in_usd, 0) + int(np.count_nonzero(segments == int(key)))
            image = out / f"{episode:02d}_{phase}_{name}_{tag}.png"
            cv2.imwrite(str(image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            records.append({"episode": episode, "phase": phase, "camera": name, "view": tag,
                            "class_pixels": classes, "png": image.name})
    operator.set_visible(True)
    return records


def execute(robot, cube, grip, sensors, operator, plan, targets, phases, initial, reset, output, probe_index,
            physics_only=False, clean=False):
    x, y, z, yaw = reset
    joints = np.r_[initial, 0.0, 0.0]
    robot.set_dof_positions(joints)
    robot.set_dof_velocities(np.zeros(9))
    robot.set_dof_position_targets(joints)
    angle = math.radians(yaw) / 2
    cube.set_world_poses(positions=[x, y, z], orientations=[math.cos(angle), 0, 0, math.sin(angle)])
    cube.set_velocities(linear_velocities=[0, 0, 0], angular_velocities=[0, 0, 0])
    fabric = SimulationManager.is_fabric_enabled()
    SimulationManager.step(steps=36, update_fabric=fabric)
    before = cube.get_world_poses()[0].numpy()[0].copy()
    resolution = plan["frame_size_wh"]
    width, height = resolution
    desired_frames = {}
    if probe_index is not None:
        for name in VISUAL_PHASES:
            indices = np.flatnonzero(phases == name)
            if indices.size:
                desired_frames[name] = int(indices[len(indices) // 2])
    state_rows, object_rows, probe_rows, action_rows, phase_rows = [], [], [], [], []
    tool_rows = []
    contact_rows = []
    gate_status = {}
    active_gate = None
    stable_frames = extra_frames = 0
    timeout = None
    max_drift = 0.0
    fps = plan["fps"]
    gripper_span = plan["gripper_span_rad"]
    gate_phases = {"hold": "grasp", "open": "release"} if "trajectory_profile" in plan else {}
    preclose = "preclose_opening" in plan
    max_wait_frames = round(plan.get("max_gate_extra_wait_s", GATE_TIMEOUT_S) * fps)
    with video_writers(output, width, height, plan["fps"], enabled=probe_index is None and not physics_only) as videos:
        index = 0
        while index < len(targets):
            target = targets[index]
            phase = str(phases[index])
            actual = robot.get_dof_positions().numpy()[0].copy()
            position, rotation = [item.numpy()[0].copy() for item in cube.get_world_poses()]
            object_rows.append([*position, *rotation])
            grip_pose = [item.numpy()[0] for item in grip.get_world_poses()]
            tool_rows.append(np.concatenate(grip_pose))
            jaw_opening = 1 - actual[7:9] / GRIP_CLOSED
            openness = float(np.clip(jaw_opening.mean(), 0.0, 1.0))
            state_rows.append([*actual[:7], openness * gripper_span])
            action_rows.append(target)
            phase_rows.append(phase)
            gate = gate_phases.get(phase)
            if gate != active_gate:
                active_gate, stable_frames, extra_frames = gate, 0, 0
            if gate or preclose:
                forces = cube.get_contact_force_matrix(dt=1 / PHYSICS_FPS).numpy()[0]
                contact_n = np.linalg.norm(forces, axis=1)
            if preclose:
                contact_rows.append(contact_n >= CONTACT_MIN_N)
            if gate:
                ready = gripper_gate_ready(gate, jaw_opening, contact_n)
                stable_frames = stable_frames + 1 if ready else 0
            capture = bool(videos) or (extra_frames == 0 and desired_frames.get(phase) == index)
            if capture:
                operator.set_gripper_pose(*grip_pose, openness)
                if videos:
                    if clean:
                        operator.set_visible(False)
                    rep.orchestrator.step(delta_time=0.0, rt_subframes=1, pause_timeline=False)
                    for name, writer in videos.items():
                        writer.write(pull_image(sensors[name], width, height).tobytes())
                    if clean:
                        operator.set_visible(True)
                else:
                    probe_rows.extend(capture_probe(sensors, output, probe_index, phase, operator, resolution))
                after_render = robot.get_dof_positions().numpy()[0]
                max_drift = max(max_drift, float(np.max(np.abs(actual - after_render))))
            closing_slide = GRIP_CLOSED * (1 - target[7] / gripper_span)
            robot.set_dof_position_targets(np.r_[target[:7], closing_slide, closing_slide])
            SimulationManager.step(steps=PHYSICS_FPS // fps, update_fabric=fabric)
            if gate and (index + 1 == len(phases) or phases[index + 1] != phase):
                if stable_frames < GATE_STABLE_FRAMES:
                    if extra_frames >= max_wait_frames:
                        timeout = gate
                        break
                    extra_frames += 1
                    continue
                gate_status[gate] = {"opening_rad": openness * gripper_span,
                                     "jaw_contact_n": contact_n.tolist(), "wait_frames": extra_frames}
            index += 1
    poses = np.asarray(object_rows)
    end = cube.get_world_poses()[0].numpy()[0]
    phases = np.asarray(phase_rows)
    quality = classify_path(before, poses, end, phases, APPROACH_PHASES if preclose else ("settle",))
    trace_fields = {}
    if preclose:
        jaw_contact = np.asarray(contact_rows, dtype=bool)
        grasp = grasp_contact_checks(phases, jaw_contact)
        quality.update(grasp)
        quality["success"] &= not grasp["jaw_contact_before_close"] and grasp["both_jaws_at_lift"]
        trace_fields["jaw_contact"] = jaw_contact
    if gate_phases:
        quality["gripper_gates"] = gate_status
        if timeout:
            quality.update(success=False, reason=f"{timeout} gate timed out")
    quality["max_dof_change_during_render"] = max_drift
    if max_drift > 0.001:
        quality["success"] = False
    np.savez_compressed(output / "trajectory.npz", state=np.asarray(state_rows, dtype=np.float32),
                        action=np.asarray(action_rows, dtype=np.float32), phase=phases, object_pose=poses,
                        tool_pose=np.asarray(tool_rows), **trace_fields)
    if probe_rows:
        write_json(output / "camera_rows.json", probe_rows)
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--usd", type=Path, default=USD, help="LiteArm pick-and-place USD scene")
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--physics-only", action="store_true")
    parser.add_argument("--clean", action="store_true",
                        help="hide the operator proxy while recording the video stream")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    usd = args.usd.expanduser().resolve()
    if not usd.is_file():
        parser.error(f"USD scene does not exist: {usd}")
    plan = json.loads((args.plans / "plans.json").read_text())
    if type(plan["fps"]) is not int or plan["fps"] <= 0 or PHYSICS_FPS % plan["fps"]:
        parser.error(f"the recording FPS must divide the {PHYSICS_FPS} Hz physics rate")
    args.out.mkdir(parents=True, exist_ok=False)
    stage, paths, sensors, operator = setup_stage(plan, args.probe, usd, args.physics_only)
    robot, cube, grip = (prims.Articulation(ROBOT), prims.RigidPrim(CUBE, contact_filter_paths=FINGERS),
                         prims.RigidPrim(GRIP))
    expected = [f"joint{i}" for i in range(1, 8)]
    if list(robot.dof_names[:7]) != expected or len(robot.dof_names) != 9:
        raise ValueError(f"unexpected articulation DOFs {robot.dof_names}")
    if "preclose_opening" in plan:
        # The authored jaw drives overshoot and reopen at the partial-opening knot.
        robot.set_dof_gains(dampings=JAW_DRIVE_DAMPING_N_S_PER_M, dof_indices=[7, 8], update_default_gains=False)
        plan["jaw_drive_damping_n_s_per_m"] = JAW_DRIVE_DAMPING_N_S_PER_M
    width, height = plan["frame_size_wh"]
    write_json(args.out / "cameras.json", {
        name: {"K": camera_intrinsics(stage.GetPrimAtPath(path), width, height)[0].tolist(),
               "T_world_camera_usd_initial": usd_world(stage.GetPrimAtPath(path)).tolist()}
        for name, path in paths.items()
    })
    records = []
    started = perf_counter()
    count = len(plan["episodes"][:args.limit])
    with (args.out / "attempts.jsonl").open("x", buffering=1) as log:
        for index, row in enumerate(plan["episodes"][:args.limit], start=1):
            with np.load(args.plans / row["npz"]) as stored:
                for attempt, (reset, offset) in enumerate(zip(stored["resets"], stored["grasp_offsets_m"], strict=True)):
                    if "frame_offsets" in stored:
                        begin, end = stored["frame_offsets"][attempt:attempt + 2]
                        action, phase = stored["actions"][begin:end], stored["phase"][begin:end]
                    else:
                        action, phase = stored["actions"][attempt], stored["phase"]
                    output = args.out / f"episode_{row['episode']:04d}_attempt_{attempt:02d}"
                    output.mkdir()
                    if args.probe or args.physics_only:
                        quality = execute(robot, cube, grip, sensors, operator, plan, action, phase,
                                          stored["initial"], reset, output, row["episode"] if args.probe else None,
                                          physics_only=args.physics_only)
                        recorded_video = False
                    else:
                        preflight = output / "preflight"
                        preflight.mkdir()
                        quality = execute(robot, cube, grip, sensors, operator, plan, action, phase,
                                          stored["initial"], reset, preflight, None, physics_only=True)
                        write_json(preflight / "quality.json", quality)
                        recorded_video = quality["success"]
                        if recorded_video:
                            quality = execute(robot, cube, grip, sensors, operator, plan, action, phase,
                                              stored["initial"], reset, output, None, clean=args.clean)
                    record = {**row, **quality, "attempt": attempt, "source": output.name,
                              "recorded_video": recorded_video, "start_xyz_m": reset[:3].tolist(),
                              "yaw_deg": float(reset[3]),
                              "grasp_height_delta_m": float(offset)}
                    print(json.dumps(record, allow_nan=False), file=log)
                    if quality["success"]:
                        records.append(record)
                        break
                    print(f"reject {output.name}: {json.dumps(quality)}", flush=True)
            print(f"finished {index}/{count}, accepted={len(records)}, seconds={perf_counter() - started:.1f}",
                  flush=True)
    manifest = {**plan, "episodes": records, "requested": count, "physics_fps": PHYSICS_FPS, "probe": args.probe,
                "physics_only": args.physics_only, "clean": args.clean,
                "hand_profile": None if args.physics_only else HAND_PROFILE,
                "evidence_kind": "isaac_sim_physx_scripted" if args.physics_only else "isaac_sim_physx_scripted_with_rtx"}
    write_json(args.out / "recording.json", manifest)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
