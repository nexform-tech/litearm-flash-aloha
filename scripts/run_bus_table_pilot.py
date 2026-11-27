#!/usr/bin/env python3
"""Run a seeded, contact-checked BUS TABLE episode in MuJoCo."""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import mujoco  # noqa: E402

from occlusion_masking.control.bus_table import ORDER, BusTablePilot, PilotError  # noqa: E402
from occlusion_masking.simulation.bus_table import build_scene_xml, reset_scene  # noqa: E402
from occlusion_masking.simulation.visibility import capture_option  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bus_table_scene.json")
    parser.add_argument("--asset-root", type=Path, default=ROOT / "data/bus_table_scene_20261127_rim/assets")
    parser.add_argument("--robot-xml", type=Path,
                        default=ROOT.parent / "litearm-vla-sim/isaac_usd/mjcf/litearm7_gripper.xml")
    parser.add_argument("--kinematics", type=Path, default=ROOT.parent.parent /
                        "sim/mujoco_sim_system/src/litearm_mujoco/kinematics.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--object", choices=ORDER, help="pick only this item")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--camera", default="front")
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    if args.seed < 0 or not 1 <= args.fps <= 120:
        parser.error("use a nonnegative seed and an FPS from 1 through 120")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a fresh or empty directory")
    try:
        config = json.loads(args.config.read_text())
        kinematics = runpy.run_path(str(args.kinematics))["Kinematics"]
        xml, assets = build_scene_xml(config, args.asset_root, args.robot_xml, seed=args.seed)
        model = mujoco.MjModel.from_xml_string(xml)
        model.camera(args.camera)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    data = mujoco.MjData(model)
    reset_scene(model, data, config, assets["layout"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scene.xml").write_text(xml)
    renderer = writer = None
    if args.video:
        renderer = mujoco.Renderer(model, height=480, width=640)
        writer = cv2.VideoWriter(
            str(args.out / "pilot.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (640, 480),
        )
        if not writer.isOpened():
            renderer.close()
            raise SystemExit("could not open the output video")
    trace = []
    option = capture_option(operator=False)
    next_frame = 0

    def observe(phase, body_id, data, command, forces):
        nonlocal next_frame
        if data.time + 1e-9 < next_frame / args.fps:
            return
        name = model.body(body_id).name if body_id is not None else None
        trace.append({
            "time_s": float(data.time), "phase": phase, "object": name, "qpos": data.qpos.tolist(),
            "tcp_xyz_m": data.site("tcp").xpos.tolist(), "command": command.tolist(), "pad_force_n": forces.tolist(),
        })
        next_frame += 1
        if renderer is not None:
            renderer.update_scene(data, camera=args.camera, scene_option=option)
            image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            label = f"{name} | {phase}" if name else phase
            cv2.putText(image, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(image)

    kin = kinematics(model, mujoco.MjData(model), ee_site_name="tcp", n_joints=7)
    pilot = BusTablePilot(model, data, config, kin, observe)
    order = (args.object,) if args.object else ORDER
    started = time.monotonic()
    failure = None
    try:
        observe("reset", None, data, pilot.command, pilot.forces)
        pilot.prepare()
        for name in order:
            pilot.pick(name)
        pilot.settle(order, timeout_s=1.8)
    except PilotError as error:
        failure = str(error)
    finally:
        if writer is not None:
            writer.release()
            renderer.close()
    summary = {
        "success": failure is None, "failure": failure, "seed": args.seed, "order": order, "fps": args.fps,
        "simulation_time_s": float(data.time), "wall_time_s": time.monotonic() - started,
        "carry_knot_joint_speeds_rad_s": pilot.carry_knots_rad_s, "events": pilot.events,
        "layout": {name: asdict(pose) for name, pose in assets["layout"].items()},
        "asset_sources": config["assets"], "frames": len(trace),
        "final_positions_m": {name: data.body(name).xpos.tolist() for name in order},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "trace.json").write_text(json.dumps(trace) + "\n")
    print(f"{data.time:.3f} s of MuJoCo simulation, {args.out}")
    if failure:
        raise SystemExit(failure)


if __name__ == "__main__":
    main()
