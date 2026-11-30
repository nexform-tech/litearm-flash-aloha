"""Plan and execute the existing scripted MuJoCo pick-and-place controller."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..simulation.mujoco import CUBE_HALF, SUBSTEPS, CollectionContract, reset_scene
from .trajectory import APPROACH_PHASES, PHASES, grasp_contact_checks, sample_trajectory

import mujoco

PRECLOSE_OPENING = 0.55
TOOL_TARGETS = {
    "start": {"position_m": (0.308, 0.112, 0.480), "pitch_deg": -21.0, "yaw_deg": 0.0},
    "finish": {"position_m": (0.293, 0.140, 0.465), "pitch_deg": -18.0, "yaw_deg": 8.0},
}


def start_and_finish_joints(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    from litearm_mujoco.kinematics import Kinematics
    from litearm_vla_sim.episode import PlanningError, R_TOP
    from litearm_vla_sim.scene import HOME_Q

    kinematics = Kinematics(model, mujoco.MjData(model), ee_site_name="tcp", n_joints=7)
    seed = HOME_Q
    poses = []
    for name, target in TOOL_TARGETS.items():
        pitch, yaw = np.deg2rad([target["pitch_deg"], target["yaw_deg"]])
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        tilt = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        turn = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        joints, solved = kinematics.ik(target["position_m"], turn @ tilt @ R_TOP, seed,
                                      max_iter=280, tol_pos=0.0002, tol_rot=0.0003, damping=0.09)
        if not solved:
            raise PlanningError(f"IK failed for the raised {name} pose")
        seed = np.asarray(joints)
        poses.append(seed)
    return poses[0], poses[1]


def task_waypoints(model, scene, finish):
    """Reuse the contact waypoints with partial closure on the descent."""
    from litearm_vla_sim.episode import plan_waypoints

    waypoints = plan_waypoints(model, scene)
    # At this opening the simulated pads are about 49 mm apart. A 24 mm
    # cube projects to at most 34 mm across them for a horizontal rotation.
    for phase in ("descend", "settle"):
        index = PHASES.index(phase)
        duration, joints, _ = waypoints[index]
        waypoints[index] = (duration, joints, PRECLOSE_OPENING)
    duration, _, opening = waypoints[-2]
    return [*waypoints[:-2], (duration, finish, opening)]


def rollout(model: mujoco.MjModel, x: float, y: float, yaw_deg: float,
            contract: CollectionContract) -> tuple[dict, dict]:
    """Simulate the actual grasp before rendering any training images."""
    from litearm_vla_sim.backend import SimBackend
    from litearm_vla_sim.scene import OBJECT_HALF, PLATE_HALF, PLATE_THICKNESS, TABLE_TOP_Z, SceneParams

    sim = SimBackend(model=model)
    start, finish = start_and_finish_joints(model)
    xyz = (x, y, TABLE_TOP_Z + CUBE_HALF)
    object_addr = reset_scene(sim, start, xyz, yaw_deg)
    tool = sim.data.body("grip_base_link")
    cube_geom = model.geom("object_geom").id
    pads = [model.geom(f"grip_finger_{side}_col_pad").id for side in ("right", "left")]
    scene = SceneParams(object_pos=xyz)
    plate = np.asarray(scene.plate_pos)
    # The reused planner adds the old object's half-height to its placing pose.
    planned_plate = (*plate[:2], float(plate[2] + CUBE_HALF - OBJECT_HALF))
    waypoints = task_waypoints(model, replace(scene, plate_pos=planned_plate), finish)
    q0, g0, *_ = sim.read()
    actions, phases = sample_trajectory(q0, g0, waypoints, contract.fps, contract.gripper_span_rad)
    qpos, states, tool_poses, contacts = [], [], [], []
    for action in actions:
        q, grip, *_ = sim.read()
        qpos.append(sim.data.qpos.copy())
        states.append([*q, grip * contract.gripper_span_rad])
        mujoco.mj_kinematics(model, sim.data)
        tool_poses.append(np.r_[tool.xpos, tool.xquat])
        touching_cube = set()
        for pair in sim.data.contact:
            first, second = int(pair.geom1), int(pair.geom2)
            if pair.efc_address >= 0 and cube_geom in (first, second):
                touching_cube.add(second if first == cube_geom else first)
        contacts.append([pad in touching_cube for pad in pads])
        sim.command(action[:7], action[7] / contract.gripper_span_rad)
        for _ in range(SUBSTEPS):
            sim._step_once()
    poses = np.asarray(qpos)
    obj = poses[:, object_addr:object_addr + 3]
    end = sim.object_position()
    jaw_contact = np.asarray(contacts, dtype=bool)
    grasp_checks = grasp_contact_checks(phases, jaw_contact)
    before_grasp = obj[np.isin(phases, APPROACH_PHASES)]
    pre_grasp = float(np.linalg.norm(before_grasp - obj[0], axis=1).max())
    lift = float(obj[:, 2].max() - obj[0, 2])
    drift = float(np.linalg.norm(obj[-15:] - end, axis=1).max())
    pair = {cube_geom, model.geom("plate").id}
    contact = any({int(item.geom1), int(item.geom2)} == pair for item in sim.data.contact)
    xy_error = float(np.linalg.norm(end[:2] - plate[:2]))
    z_error = float(abs(end[2] - (plate[2] + PLATE_THICKNESS + CUBE_HALF)))
    success = (contact and pre_grasp < 0.002 and lift >= 0.025 and drift < 0.003
               and xy_error < PLATE_HALF - np.sqrt(2) * CUBE_HALF - 0.003 and z_error < 0.0035
               and np.isfinite(poses).all() and np.isfinite(actions).all())
    success = success and not grasp_checks["jaw_contact_before_close"] and grasp_checks["both_jaws_at_lift"]
    quality = {"success": bool(success), "plate_contact": contact, "pre_grasp_m": pre_grasp,
               "lift_m": lift, "final_drift_m": drift, "place_xy_error_m": xy_error,
               "place_z_error_m": z_error, "final_xyz_m": end.tolist(), "frames": len(poses), **grasp_checks}
    return {"qpos": poses, "state": np.asarray(states, dtype=np.float32),
            "action": actions.astype(np.float32), "phase": phases, "tool_pose": np.asarray(tool_poses),
            "jaw_contact": jaw_contact}, quality
