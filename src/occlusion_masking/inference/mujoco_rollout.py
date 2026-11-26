"""Shared scene initialization and placement checks for MuJoCo policy rollouts."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..control.pick_place import start_and_finish_joints
from ..simulation import mujoco as mujoco_scene

@dataclass(frozen=True)
class RolloutConfig:
    max_steps: int
    execute_steps: int
    stable_frames: int
    min_lift_m: float
    max_cube_drift_m: float
    plate_edge_margin_m: float
    plate_z_tolerance_m: float
    retreat_z_m: float
    retreat_open_fraction: float

    def validate(self, chunk_size: int) -> None:
        counts = (self.max_steps, self.execute_steps, self.stable_frames)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("rollout step and frame counts must be positive integers")
        if self.execute_steps > chunk_size or not 2 <= self.stable_frames <= self.max_steps:
            raise ValueError("execution steps must fit in the action chunk, and stability needs at least two frames")
        thresholds = (self.min_lift_m, self.max_cube_drift_m, self.plate_edge_margin_m,
                      self.plate_z_tolerance_m, self.retreat_z_m)
        if not np.isfinite(thresholds).all() or min(thresholds) <= 0 or not 0 <= self.retreat_open_fraction <= 1:
            raise ValueError("rollout thresholds must be finite and positive, with an opening fraction in [0, 1]")


def load_scene(args, collection, episode):
    arm_source = args.arm_root.resolve() / "src"
    sim_source = args.sim_root.resolve() / "src"
    gripper = Path(collection["gripper"]["source"])
    if args.gripper_root is not None:
        gripper = args.gripper_root.resolve() / "src/litegrip_mujoco/constants.py"
    reference = args.reference_contract or Path(collection["reference_contract"])
    sys.path[:0] = [str(sim_source), str(arm_source)]
    os.environ["LITEARM_SIM_MODEL"] = str(arm_source / "litearm_mujoco/assets/litearm7.xml")
    os.environ["LITEGRIP_SIM_MODEL"] = str(gripper.parent / "assets/litegrip.xml")
    from litearm_vla_sim.backend import SimBackend

    contract = mujoco_scene.CollectionContract.from_sources(reference.resolve(), gripper)
    if ((contract.fps, contract.width, contract.height) != (collection["fps"], *collection["image_size_wh"])
            or contract.gripper_span_rad != collection["gripper"]["sim_full_open_rad"]
            or collection["state_units"] != ["rad"] * 8
            or collection["action_units"] != ["rad_absolute"] * 7 + ["opening_rad"]):
        raise ValueError("the collection and simulator disagree on cadence, images, or joint and gripper units")
    camera_spec = mujoco_scene.CAMERAS.get(collection["camera"])
    if json.loads(json.dumps(camera_spec)) != collection["camera_spec"]:
        raise ValueError("the collection's camera parameters must match the rendering preset")

    sim = SimBackend(realtime=False, model=mujoco_scene.build_scene(contract))
    start, _ = start_and_finish_joints(sim.model)
    mujoco_scene.reset_scene(sim, start, episode["start_xyz_m"], episode["yaw_deg"])
    return contract, sim


def placement(sim, positions, settings: RolloutConfig) -> dict:
    from litearm_vla_sim.scene import PLATE_HALF, PLATE_THICKNESS, SceneParams

    end = positions[-1]
    plate = np.asarray(SceneParams().plate_pos)
    lift = max(position[2] for position in positions) - positions[0][2]
    drift = np.linalg.norm(np.asarray(positions[-settings.stable_frames:]) - end, axis=1).max()
    xy_error = np.linalg.norm(end[:2] - plate[:2])
    z_error = abs(end[2] - (plate[2] + PLATE_THICKNESS + mujoco_scene.CUBE_HALF))
    pair = {sim.model.geom("object_geom").id, sim.model.geom("plate").id}
    contact = any({int(row.geom1), int(row.geom2)} == pair for row in sim.data.contact)
    plate_limit = PLATE_HALF - np.sqrt(2) * mujoco_scene.CUBE_HALF - settings.plate_edge_margin_m
    success = (len(positions) >= settings.stable_frames and contact and lift >= settings.min_lift_m
               and drift < settings.max_cube_drift_m and xy_error < plate_limit
               and z_error < settings.plate_z_tolerance_m)
    return {"success": bool(success), "plate_contact": contact, "lift_m": float(lift),
            "place_xy_error_m": float(xy_error), "place_z_error_m": float(z_error),
            "final_cube_drift_m": float(drift), "final_cube_xyz_m": end.tolist()}
