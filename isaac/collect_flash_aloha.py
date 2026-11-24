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

from build_dataset import (
    GRIP, GRIP_CLOSED, OBJECT, ROBOT, USD, WRIST, CameraSensor, RtxCamera, app,
    app_utils, camera_intrinsics, label, local_look_at, prims, rep, stage_utils, usd_world,
)
import cv2
import numpy as np
from isaacsim.core.simulation_manager import SimulationManager
from operator_proxy import OperatorProxy, _set_pose, bind, make_material
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

CUBE = "/World/FlashSmallRedCube"
GEOMETRY = "/litearm7_pick_place/Geometry"
PLATE = f"{GEOMETRY}/plate"
PHYSICS_FPS = 120
VISUAL_PHASES = ("hover", "descend", "close", "carry", "open", "home")


def write_json(path: Path, value) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def add_camera(stage, name, spec):
    position, target, fovy, up = spec
    camera = UsdGeom.Camera.Define(stage, f"/World/Flash_{name}")
    _set_pose(UsdGeom.Xformable(camera), translate=position, orient=local_look_at(position, target, up))
    vertical = 15.71625
    camera.CreateVerticalApertureAttr(vertical)
    camera.CreateHorizontalApertureAttr(vertical * 4 / 3)
    camera.CreateFocalLengthAttr(vertical / (2 * math.tan(math.radians(fovy) / 2)))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.008, 10.0))
    camera.CreateExposureAttr(-3.0)
    return str(camera.GetPath())


def setup_stage(plan: dict, probe: bool, usd: Path):
    ok, stage = stage_utils.open_stage(str(usd))
    if not ok:
        raise RuntimeError(f"failed to open {usd}")
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(100000)
    stage.GetPrimAtPath(OBJECT).SetActive(False)
    cube = UsdGeom.Cube.Define(stage, CUBE)
    cube.CreateSizeAttr(plan["cube_side_m"])
    cube.AddTranslateOp().Set(Gf.Vec3d(.30, -.02, .152))
    bind(cube.GetPrim(), make_material(stage, "/World/FlashRed", (.83, .025, .018), .55))
    cube_prim = cube.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(cube_prim)
    UsdPhysics.CollisionAPI.Apply(cube_prim)
    UsdPhysics.MassAPI.Apply(cube_prim).CreateMassAttr(1000 * plan["cube_side_m"] ** 3)
    physics_material = UsdShade.Material.Define(stage, "/World/FlashCubePhysics")
    properties = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    properties.CreateStaticFrictionAttr(1.0)
    properties.CreateDynamicFrictionAttr(.85)
    UsdShade.MaterialBindingAPI.Apply(cube_prim).Bind(physics_material, materialPurpose="physics")
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.CollisionAPI) and (path == CUBE or "finger" in path or "plate" in path):
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateRestOffsetAttr(0.0)
            collision.CreateContactOffsetAttr(0.0015)
    physics = next(prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene))
    PhysxSchema.PhysxSceneAPI.Apply(physics).CreateTimeStepsPerSecondAttr(PHYSICS_FPS)

    label(ROBOT, "arm")
    label(GRIP, "gripper")
    label(f"{GEOMETRY}/table", "table")
    label(PLATE, "plate")
    label(CUBE, "cube")
    operator = OperatorProxy.behind_robot(stage)
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith(operator.root_path) and prim.IsA(UsdGeom.Gprim):
            label(str(prim.GetPath()), "operator")
    paths = {"wrist": WRIST, "front": add_camera(stage, "front", plan["camera_spec"])}
    if probe:
        paths["legacy"] = add_camera(stage, "legacy", plan["baseline_camera_spec"])
    annotators = ["rgb", "semantic_segmentation"] if probe else ["rgb"]
    width, height = plan["frame_size_wh"]
    sensors = {name: CameraSensor(RtxCamera(path), resolution=(height, width), annotators=annotators)
               for name, path in paths.items()}
    rep.orchestrator.set_capture_on_play(False)
    app_utils.play(commit=True)
    for _ in range(6):
        app.update()
    return stage, paths, sensors, operator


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


def classify_path(before, poses, end, phases) -> dict:
    baseline = float(np.linalg.norm(poses[phases == "settle"][:, :3] - before, axis=1).max())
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


def pull_image(sensor, width, height) -> np.ndarray:
    rgb, _ = sensor.get_data("rgb")
    if rgb is None:
        raise RuntimeError("Isaac camera did not return RGB")
    return rgb.numpy().reshape(height, width, 3)


def execute(robot, cube, grip, sensors, operator, plan, targets, phases, initial, reset, output, probe_index,
            physics_only=False):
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
    desired_frames = {name: int(np.flatnonzero(phases == name)[len(np.flatnonzero(phases == name)) // 2])
                      for name in VISUAL_PHASES} if probe_index is not None else {}
    state_rows, object_rows, probe_rows = [], [], []
    max_drift = 0.0
    with video_writers(output, width, height, plan["fps"], enabled=probe_index is None and not physics_only) as videos:
        for index, target in enumerate(targets):
            actual = robot.get_dof_positions().numpy()[0].copy()
            position, rotation = [item.numpy()[0].copy() for item in cube.get_world_poses()]
            object_rows.append([*position, *rotation])
            openness = float(np.clip(1 - np.mean(actual[7:9]) / GRIP_CLOSED, 0.0, 1.0))
            state_rows.append([*actual[:7], openness * plan["gripper_span_rad"]])
            phase = str(phases[index])
            capture = bool(videos) or desired_frames.get(phase) == index
            if capture:
                grip_pose = [item.numpy()[0] for item in grip.get_world_poses()]
                operator.set_gripper_pose(*grip_pose)
                if videos:
                    rep.orchestrator.step(delta_time=0.0, rt_subframes=1, pause_timeline=False)
                    for name, writer in videos.items():
                        writer.write(pull_image(sensors[name], width, height).tobytes())
                else:
                    probe_rows.extend(capture_probe(sensors, output, probe_index, phase, operator, resolution))
                after_render = robot.get_dof_positions().numpy()[0]
                max_drift = max(max_drift, float(np.max(np.abs(actual - after_render))))
            closing_slide = GRIP_CLOSED * (1 - target[7] / plan["gripper_span_rad"])
            robot.set_dof_position_targets(np.r_[target[:7], closing_slide, closing_slide])
            SimulationManager.step(steps=PHYSICS_FPS // plan["fps"], update_fabric=fabric)
    poses = np.asarray(object_rows)
    end = cube.get_world_poses()[0].numpy()[0]
    quality = classify_path(before, poses, end, phases)
    quality["max_dof_change_during_render"] = max_drift
    if max_drift > 0.001:
        quality["success"] = False
    np.savez_compressed(output / "trajectory.npz", state=np.asarray(state_rows, dtype=np.float32),
                        action=targets.astype(np.float32), phase=phases, object_pose=poses)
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
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    usd = args.usd.expanduser().resolve()
    if not usd.is_file():
        parser.error(f"USD scene does not exist: {usd}")
    plan = json.loads((args.plans / "plans.json").read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    stage, paths, sensors, operator = setup_stage(plan, args.probe, usd)
    robot, cube, grip = prims.Articulation(ROBOT), prims.RigidPrim(CUBE), prims.RigidPrim(GRIP)
    expected = [f"joint{i}" for i in range(1, 8)]
    if list(robot.dof_names[:7]) != expected or len(robot.dof_names) != 9:
        raise ValueError(f"unexpected articulation DOFs {robot.dof_names}")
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
                for attempt, (action, reset, offset) in enumerate(zip(
                        stored["actions"], stored["resets"], stored["grasp_offsets_m"], strict=True)):
                    output = args.out / f"episode_{row['episode']:04d}_attempt_{attempt:02d}"
                    output.mkdir()
                    if args.probe or args.physics_only:
                        quality = execute(robot, cube, grip, sensors, operator, plan, action, stored["phase"],
                                          stored["initial"], reset, output, row["episode"] if args.probe else None,
                                          physics_only=args.physics_only)
                        recorded_video = False
                    else:
                        preflight = output / "preflight"
                        preflight.mkdir()
                        quality = execute(robot, cube, grip, sensors, operator, plan, action, stored["phase"],
                                          stored["initial"], reset, preflight, None, physics_only=True)
                        write_json(preflight / "quality.json", quality)
                        recorded_video = quality["success"]
                        if recorded_video:
                            quality = execute(robot, cube, grip, sensors, operator, plan, action, stored["phase"],
                                              stored["initial"], reset, output, None)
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
                "physics_only": args.physics_only,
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
