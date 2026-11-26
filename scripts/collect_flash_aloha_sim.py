#!/usr/bin/env python3
"""Collect contact-verified, spatially split LiteArm demonstrations in MuJoCo."""
from __future__ import annotations

import argparse
import csv
import json
import os
import runpy
import sys
import time
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from occlusion_masking.simulation_hand import HAND_PROFILE, SKIN_RGB, WRIST_ANCHOR, hand_faces, hand_surface
from occlusion_masking.simulation_trajectory import (
    APPROACH_PHASES, PHASES, TRAJECTORY_PROFILE, grasp_contact_checks, sample_trajectory,
)

SIM_PROJECT = ROOT.parent / "litearm-vla-sim"
REFERENCE_CONTRACT = ROOT.parent / "lerobot_robot_litearm/src/lerobot_robot_litearm/_hardware/contract.py"
SUBSTEPS = 40
CUBE_HALF = 0.012
PRECLOSE_OPENING = 0.55
TASK = "Pick up the small red cube and place it on the green plate."
X_BOUNDS = (0.235, 0.365)
Y_BOUNDS = (-0.090, 0.047)
NX, NY = 10, 8
REFERENCE_GROUP = 4
OPERATOR_GROUP = 5
HAND_MESH = "operator_hand_skin"
HAND_YAW_QUAT = np.array([0.0, 0.0, 0.0, 1.0])
SHOULDER = np.array([-0.175, -0.12, 0.53])
TOOL_TARGETS = {
    "start": {"position_m": (0.308, 0.112, 0.480), "pitch_deg": -21.0, "yaw_deg": 0.0},
    "finish": {"position_m": (0.293, 0.140, 0.465), "pitch_deg": -18.0, "yaw_deg": 8.0},
}
CAMERAS = {
    # position, look-at point, vertical FOV in degrees, up vector
    "legacy_overhead": ((0.31, 0.0, 1.10), (0.31, -0.04, 0.16), 45.0, (0, 1, 0)),
    "table_near": ((0.41, 0.04, 0.63), (0.31, 0.035, 0.145), 42.0, (-1, 0, 0)),
    "table_front": ((0.54, 0.04, 0.66), (0.33, 0.035, 0.145), 42.0, (-1, 0, 0)),
    "table_tight": ((0.44, 0.04, 0.59), (0.325, 0.035, 0.145), 38.0, (-1, 0, 0)),
    "table_steep": ((0.515, 0.035, 0.69), (0.36, 0.038, 0.145), 37.0, (-1, 0, 0)),
    "table_high": ((0.50, 0.053, 0.98), (0.232, 0.055, 0.20), 43.0, (-1, 0, 0)),
    "table_outward": ((0.50, 0.053, 0.98), (0.380, 0.055, 0.20), 39.0, (-1, 0, 0)),
}


@dataclass(frozen=True)
class CollectionContract:
    reference_contract: Path
    gripper_constants: Path
    fps: int
    width: int
    height: int
    gripper_span_rad: float
    state_names: tuple[str, ...]

    @classmethod
    def from_sources(cls, reference_contract: Path, gripper_constants: Path):
        # These modules contain constants and are read from trusted local checkouts.
        reference = runpy.run_path(str(reference_contract))
        gripper = runpy.run_path(str(gripper_constants))
        names = tuple(reference["ACTION_NAMES"])
        expected = tuple(f"joint{index}.pos" for index in range(1, 8)) + ("gripper.pos",)
        if names != expected:
            raise ValueError(f"expected LiteArm state/action names {expected}; got {names}")
        fps, width, height = (reference[key] for key in ("CAMERA_FPS", "CAMERA_WIDTH", "CAMERA_HEIGHT"))
        if any(type(value) is not int or value <= 0 for value in (fps, width, height)):
            raise ValueError("camera FPS and dimensions must be positive integers")
        span = gripper["POS_CLOSED_RAD"] - gripper["POS_OPEN_RAD"]
        if not np.isfinite(span) or span <= 0:
            raise ValueError("the simulated gripper opening range must be positive and finite")
        return cls(reference_contract, gripper_constants, fps, width, height, span, names)


def write_json(path: Path, data) -> None:
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to save {path}")


def build_scene(contract: CollectionContract) -> mujoco.MjModel:
    from litearm_vla_sim.scene import SceneParams, _lookat_quat, build_spec

    spec = build_spec(SceneParams())
    # The orange end-effector reference mesh overlaps the mounted gripper.
    # Keep the reference geometry and TCP in the model for FK and physics.
    if (reference := spec.geom("ee_vis")) is not None:
        reference.group = REFERENCE_GROUP
    spec.site("tcp").group = REFERENCE_GROUP
    spec.geom("object_geom").size = [CUBE_HALF] * 3
    spec.geom("object_geom").rgba = [0.90, 0.028, 0.020, 1.0]
    for name, (position, target, fovy, up) in CAMERAS.items():
        spec.worldbody.add_camera(name=name, pos=position, quat=_lookat_quat(position, target, up), fovy=fovy)
    skin = spec.add_material(name="operator_skin", rgba=[*SKIN_RGB, 1.0], specular=0.12, shininess=0.18)
    parts = [
        ("torso", (-0.30, -0.15, 0.41), "capsule", [0.095, 0.17], [0.15, 0.22, 0.32], False),
        ("head", (-0.31, -0.14, 0.685), "sphere", [0.077], [0.66, 0.43, 0.30], False),
        ("upper", SHOULDER, "capsule", [0.042, 0.165], [0.15, 0.22, 0.32], True),
        ("forearm", SHOULDER, "capsule", [0.027, 0.15], SKIN_RGB, True),
    ]
    shapes = {"capsule": mujoco.mjtGeom.mjGEOM_CAPSULE, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE}
    for name, position, shape, size, color, mocap in parts:
        body = spec.worldbody.add_body(name=f"operator_{name}", pos=position, mocap=mocap)
        geom = body.add_geom(name=f"operator_{name}_geom", type=shapes[shape], size=size, rgba=[*color, 1.0],
                             group=OPERATOR_GROUP, contype=0, conaffinity=0)
        if name == "forearm":
            geom.material = skin.name
    points, normals = hand_surface(1.0)
    faces = hand_faces().ravel().tolist()
    spec.add_mesh(name=HAND_MESH, uservert=points.ravel().tolist(), usernormal=normals.ravel().tolist(),
                  userface=faces, userfacenormal=faces)
    hand = spec.worldbody.add_body(name="operator_hand", pos=SHOULDER, mocap=True)
    hand.add_geom(name="operator_hand_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=HAND_MESH,
                  material=skin.name, group=OPERATOR_GROUP, contype=0, conaffinity=0)
    model = spec.compile()
    model.opt.timestep = 1.0 / (contract.fps * SUBSTEPS)
    model.vis.global_.offwidth = max(contract.width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(contract.height, model.vis.global_.offheight)
    model.vis.quality.shadowsize = 512
    model.vis.quality.offsamples = 2
    return model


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
    sim.data.qpos[:7] = start
    sim.command(start, 1.0)
    tool = sim.data.body("grip_base_link")
    object_addr = int(model.joint("object_free").qposadr[0])
    cube_geom = model.geom("object_geom").id
    pads = [model.geom(f"grip_finger_{side}_col_pad").id for side in ("right", "left")]
    xyz = (x, y, TABLE_TOP_Z + CUBE_HALF)
    yaw = np.deg2rad(yaw_deg)
    sim.data.qpos[object_addr:object_addr + 7] = (*xyz, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    mujoco.mj_forward(model, sim.data)
    for _ in range(240):
        sim._step_once()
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


class Replay:
    def __init__(self, model: mujoco.MjModel, renderer: mujoco.Renderer):
        self.model, self.renderer = model, renderer
        self.data = mujoco.MjData(model)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0  # collision proxies
        self.option.geomgroup[REFERENCE_GROUP] = 0
        self.option.sitegroup[REFERENCE_GROUP] = 0
        self.hand_id = int(model.body("operator_hand").mocapid[0])
        self.mesh_id = model.mesh(HAND_MESH).id
        self.mesh_origin = model.mesh_pos[self.mesh_id]
        self.mesh_rotation = np.empty(9)
        mujoco.mju_quat2Mat(self.mesh_rotation, model.mesh_quat[self.mesh_id])
        self.mesh_rotation = self.mesh_rotation.reshape(3, 3)
        self.hand_opening = 1.0
        self.opening = 1.0

    def set_pose(self, pose: np.ndarray, opening: float) -> None:
        self.data.qpos[:] = pose
        mujoco.mj_kinematics(self.model, self.data)
        grip = self.data.body("grip_base_link")
        self.data.mocap_pos[self.hand_id] = grip.xpos
        hand_quat = self.data.mocap_quat[self.hand_id]
        mujoco.mju_mulQuat(hand_quat, grip.xquat, HAND_YAW_QUAT)
        wrist_offset = np.empty(3)
        mujoco.mju_rotVecQuat(wrist_offset, WRIST_ANCHOR, hand_quat)
        wrist = grip.xpos + wrist_offset
        self.opening = opening
        span = wrist - SHOULDER
        length = np.linalg.norm(span)
        direction = span / length
        lateral = np.array([0.0, -1.0, -0.2])
        lateral -= direction * (lateral @ direction)
        lateral /= np.linalg.norm(lateral)
        t = min(length, (0.33**2 - 0.30**2 + length**2) / (2 * length))
        elbow = SHOULDER + t * direction + np.sqrt(max(0.0, 0.33**2 - t**2)) * lateral
        for name, start, stop in (("upper", SHOULDER, elbow), ("forearm", elbow, wrist)):
            mocap = int(self.model.body(f"operator_{name}").mocapid[0])
            delta = stop - start
            self.data.mocap_pos[mocap] = (start + stop) / 2
            mujoco.mju_quatZ2Vec(self.data.mocap_quat[mocap], delta / np.linalg.norm(delta))
        mujoco.mj_forward(self.model, self.data)

    def _pose_hand(self) -> None:
        if self.opening == self.hand_opening:
            return
        points, normals = hand_surface(self.opening)
        model, index = self.model, self.mesh_id
        vertex_start = model.mesh_vertadr[index]
        normal_start = model.mesh_normaladr[index]
        # MuJoCo compiles each mesh into its own centered, rotated frame.
        model.mesh_vert[vertex_start:vertex_start + len(points)] = (points - self.mesh_origin) @ self.mesh_rotation
        model.mesh_normal[normal_start:normal_start + len(normals)] = normals @ self.mesh_rotation
        # The pinned classic renderer owns the OpenGL and MuJoCo contexts.
        if self.renderer._gl_context is not None:
            self.renderer._gl_context.make_current()
        mujoco.mjr_uploadMesh(model, self.renderer._mjr_context, index)
        self.hand_opening = self.opening

    def image(self, camera: str, operator: bool, segmentation: bool = False) -> np.ndarray:
        self.option.geomgroup[OPERATOR_GROUP] = operator
        if operator:
            self._pose_hand()
        if segmentation:
            self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, camera=camera, scene_option=self.option)
            return self.renderer.render()
        finally:
            if segmentation:
                self.renderer.disable_segmentation_rendering()


def write_projection_config(replay: Replay, run: Path, camera: str,
                            contract: CollectionContract, mask_model: Path) -> Path:
    from litearm_vla_sim.scene import CAM_WRIST
    from occlusion_masking.flash_aloha import load_masking_config

    model, data = replay.model, replay.data
    mujoco.mj_forward(model, data)

    def pose(position, rotation):
        transform = np.eye(4)
        transform[:3, 3] = position
        transform[:3, :3] = rotation.reshape(3, 3)
        return transform

    transforms = {}
    for name, key in ((camera, "front"), (CAM_WRIST, "wrist")):
        optics = model.camera(name)
        cam = data.camera(name)
        focal = contract.height / (2 * np.tan(np.deg2rad(optics.fovy[0]) / 2))
        np.save(run / f"K_{key}.npy", [[focal, 0, contract.width / 2], [0, focal, contract.height / 2], [0, 0, 1]])
        transforms[key] = pose(cam.xpos, cam.xmat) @ np.diag([1, -1, -1, 1])
    # The MuJoCo source places the arm base geometry directly in worldbody.
    base, grip = data.body("world"), data.body("grip_base_link")
    np.save(run / "T_front_base.npy", np.linalg.inv(transforms["front"]) @ pose(base.xpos, base.xmat))
    np.save(run / "T_ee_wrist.npy", np.linalg.inv(pose(grip.xpos, grip.xmat)) @ transforms["wrist"])
    source = load_masking_config(ROOT / "configs/flash_aloha_litearm/masking.yaml")
    calibration = {
        **source["calibration"], "image_size": [contract.width, contract.height], "model": str(mask_model),
        "overhead_camera": {"name": "observation.images.front", "intrinsics": "K_front.npy"},
        "arms": {"self": {"wrist_camera": "observation.images.wrist", "intrinsics": "K_wrist.npy",
                          "camera_on_end_effector": "T_ee_wrist.npy", "base_in_overhead": "T_front_base.npy"}},
    }
    path = run / "masking.json"
    write_json(path, {"calibration": calibration, "strategies": source["strategies"]})
    return path


def probe(replay: Replay, run: Path, selected_camera: str,
          contract: CollectionContract, mask_model: Path) -> None:
    from litearm_vla_sim.scene import CAM_WRIST
    from occlusion_masking.flash_aloha import FlashAlohaMasker

    frames_dir = run / "pairs"
    frames_dir.mkdir()
    model = replay.model
    surface_ids = [model.geom(key).id for key in ("table", "plate", "object_geom")]
    operator_ids = np.flatnonzero(model.geom_group == OPERATOR_GROUP)
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(i)) or ""
                  for i in model.geom_bodyid]
    arm_ids = [i for i, name in enumerate(body_names) if name.startswith(("Link", "base_link"))]
    grip_ids = [i for i, name in enumerate(body_names) if name.startswith("grip_")]
    front_key = "observation.images.front"
    mask_path = write_projection_config(replay, run, selected_camera, contract, mask_model)
    maskers = {name: FlashAlohaMasker(name, mask_path) for name in ("end_effector", "end_effector_tuned")}
    rows, mask_rows, fk_errors = [], [], []
    for case, (x, y) in enumerate((x, y) for x in np.linspace(*X_BOUNDS, 3)
                                  for y in np.linspace(*Y_BOUNDS, 3)):
        trace, quality = rollout(model, x, y, 0.0, contract)
        if not quality["success"]:
            raise RuntimeError(f"pilot grasp failed at {x}, {y}: {quality}")
        probe_frames = {"start": 0, "end": len(trace["phase"]) - 1}
        for tag, phase in (("approach", "descend"), ("grasp", "close"), ("carry", "carry"), ("place", "open")):
            indices = np.flatnonzero(trace["phase"] == phase)
            probe_frames[tag] = int(indices[len(indices) // 2])
        for phase, index in probe_frames.items():
            replay.set_pose(trace["qpos"][index], float(trace["state"][index, 7]) / contract.gripper_span_rad)
            q = trace["state"][index, :7]
            fk = maskers["end_effector"].arm.pose(q, "wrist")[:3, 3]
            fk_errors.append(float(np.linalg.norm(fk - replay.data.body("Link6").xpos)))
            for camera in (*CAMERAS, CAM_WRIST):
                marked = replay.image(camera, operator=True, segmentation=True)
                clean = replay.image(camera, operator=False, segmentation=True)
                ids = np.where(marked[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), marked[:, :, 0], -1)
                clean_ids = np.where(clean[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), clean[:, :, 0], -1)
                rows.append({
                    "camera": camera, "case": case, "x_m": x, "y_m": y, "phase": phase, "frame": index,
                    "work_surface_fraction": float(np.isin(ids, surface_ids).mean()),
                    "arm_fraction": float(np.isin(ids, arm_ids).mean()),
                    "operator_fraction": float(np.isin(ids, operator_ids).mean()),
                    "cube_pixels": int(np.count_nonzero(ids == surface_ids[-1])),
                    "cube_pixels_clean": int(np.count_nonzero(clean_ids == surface_ids[-1])),
                    "gripper_pixels": int(np.isin(ids, grip_ids).sum()),
                })
                if camera == selected_camera:
                    cube = ids == surface_ids[-1]
                    human = np.isin(ids, operator_ids)
                    work = np.isin(ids, surface_ids)
                    for strategy, masker in maskers.items():
                        mask = masker.render_masks(q, {front_key: (contract.width, contract.height)})[front_key] > 0
                        mask_rows.append({
                            "case": case, "phase": phase, "strategy": strategy,
                            "masked_pixels": int(mask.sum()), "cube_pixels": int(cube.sum()),
                            "cube_remaining_pixels": int((cube & ~mask).sum()),
                            "operator_pixels": int(human.sum()), "operator_remaining_pixels": int((human & ~mask).sum()),
                            "work_pixels": int(work.sum()), "work_remaining_pixels": int((work & ~mask).sum()),
                        })
                        if case == 4:
                            save_rgb(frames_dir / f"{case:02d}_{phase}_{camera}_{strategy}.png",
                                     np.where(mask[:, :, None], 0, replay.image(camera, True)))
                if case == 4 or (case in (0, 8) and phase == "start"):
                    for tag, operator in (("operator", True), ("clean", False)):
                        save_rgb(frames_dir / f"{case:02d}_{phase}_{camera}_{tag}.png",
                                 replay.image(camera, operator))
    write_csv(run / "camera_frames.csv", rows)
    write_csv(run / "projection_masks.csv", mask_rows)
    write_json(run / "projection_calibration.json", {
        "image_size_wh": [contract.width, contract.height], "camera": selected_camera, "sample_count": len(fk_errors),
        "fk_link6_translation_max_m": max(fk_errors),
        "strategies": {name: masker.contract() for name, masker in maskers.items()},
    })
    summary = {}
    for camera in (*CAMERAS, CAM_WRIST):
        selected = [row for row in rows if row["camera"] == camera]
        cube = [row["cube_pixels"] for row in selected if row["phase"] == "start"]
        means = ["work_surface_fraction", "arm_fraction", "operator_fraction", "gripper_pixels"]
        summary[camera] = {
            **{key: float(np.mean([row[key] for row in selected])) for key in means},
            "sample_count": len(selected),
            "start_cube_pixels_min": min(cube), "start_cube_pixels_mean": float(np.mean(cube)),
            "cube_visible_all_phases": sum(row["cube_pixels"] >= 20 for row in selected),
        }
    write_json(run / "camera_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def split_cells() -> dict[str, list[tuple[int, int]]]:
    cells: dict[str, list[tuple[int, int]]] = {"train": [], "test": []}
    for ix in range(NX):
        for iy in range(NY):
            cells["test" if (ix + 2 * iy) % 5 == 0 else "train"].append((ix, iy))
    return cells


def sample_position(rng, cell: tuple[int, int]) -> tuple[float, float, float]:
    ix, iy = cell
    fx, fy = rng.uniform(0.14, 0.86, size=2)
    x = X_BOUNDS[0] + (ix + fx) * (X_BOUNDS[1] - X_BOUNDS[0]) / NX
    y = Y_BOUNDS[0] + (iy + fy) * (Y_BOUNDS[1] - Y_BOUNDS[0]) / NY
    return float(x), float(y), float(rng.uniform(-15.0, 15.0))


def archive_starts(args) -> dict[str, list[dict]]:
    if args.start_manifest is None:
        return {}
    rows = json.loads(args.start_manifest.read_text())["episodes"]
    cells = split_cells()
    starts = {}
    for split in cells:
        count = getattr(args, split)
        selected = [row for row in rows if row["split"] == split][:count]
        if len(selected) != count or any(not row["success"] or tuple(row["cell"]) not in cells[split]
                                          for row in selected):
            raise ValueError(f"{args.start_manifest} needs {count} accepted {split} starts in their original cells")
        starts[split] = selected
    return starts


def plan_for_isaac(model: mujoco.MjModel, run: Path, args, contract: CollectionContract) -> None:
    """Export IK targets and candidate resets. Isaac owns contacts and observations."""
    from litearm_vla_sim.episode import PlanningError
    from litearm_vla_sim.scene import OBJECT_HALF, TABLE_TOP_Z, SceneParams

    start, finish = start_and_finish_joints(model)
    rng = np.random.default_rng(args.seed)
    cells = split_cells()
    starts = archive_starts(args)
    records = []
    height_offsets = np.asarray(args.isaac_grasp_height_offset_mm, dtype=float) / 1000.0
    for split, count in (("train", args.train), ("test", args.test)):
        ordered = [cells[split][index] for index in rng.permutation(len(cells[split]))]
        for i in range(count):
            episode = len(records)
            archived = starts[split][i] if starts else None
            cell = tuple(archived["cell"]) if archived else ordered[i % len(ordered)]
            trial_actions, trial_phases, trial_poses, trial_offsets = [], [], [], []
            if archived:
                x, y, _ = archived["start_xyz_m"]
                candidates = [(x, y, archived["yaw_deg"], offset) for offset in height_offsets]
                candidates += [(*sample_position(rng, cell), offset) for offset in height_offsets]
            else:
                candidates = [(*sample_position(rng, cell), height_offsets[trial % len(height_offsets)])
                              for trial in range(8)]
            for x, y, yaw, offset in candidates:
                scene = SceneParams(object_pos=(x, y, TABLE_TOP_Z + CUBE_HALF + offset))
                plate = scene.plate_pos
                try:
                    waypoints = task_waypoints(model, replace(
                        scene, plate_pos=(*plate[:2], plate[2] + CUBE_HALF - OBJECT_HALF
                                          + args.isaac_release_height_mm / 1000.0),
                    ), finish)
                except PlanningError:
                    continue
                actions, phases = sample_trajectory(start, 1.0, waypoints, contract.fps,
                                                    contract.gripper_span_rad)
                trial_actions.append(actions)
                trial_phases.append(phases)
                trial_poses.append([x, y, TABLE_TOP_Z + CUBE_HALF, yaw])
                trial_offsets.append(offset)
            if not trial_actions:
                raise RuntimeError(f"no IK solution in {split} cell {cell}")
            name = f"episode_{episode:04d}.npz"
            frame_offsets = np.r_[0, np.cumsum([len(trial) for trial in trial_actions])]
            np.savez_compressed(run / name, initial=start, actions=np.concatenate(trial_actions),
                                phase=np.concatenate(trial_phases), frame_offsets=frame_offsets,
                                resets=trial_poses, grasp_offsets_m=trial_offsets)
            records.append({"episode": episode, "split": split, "cell": list(cell), "npz": name})
    write_json(run / "plans.json", {
        "control_source": "scripted_ik_absolute_joint_targets", "seed": args.seed,
        "trajectory_profile": TRAJECTORY_PROFILE, "release_height_delta_m": args.isaac_release_height_mm / 1000.0,
        "preclose_opening": PRECLOSE_OPENING,
        "tool_targets": TOOL_TARGETS,
        "max_gate_extra_wait_s": 0.20,
        "start_manifest": str(args.start_manifest) if args.start_manifest else None,
        "fps": contract.fps, "frame_size_wh": [contract.width, contract.height], "cube_side_m": 2 * CUBE_HALF,
        "gripper_span_rad": contract.gripper_span_rad, "task": TASK, "state_names": list(contract.state_names),
        "camera": args.camera, "camera_spec": CAMERAS[args.camera],
        "baseline_camera_spec": CAMERAS["legacy_overhead"],
        "bounds_m": {"x": X_BOUNDS, "y": Y_BOUNDS}, "grid_xy": [NX, NY],
        "reference_contract": str(contract.reference_contract), "episodes": records,
    })


def collect(replay: Replay, run: Path, args, contract: CollectionContract) -> None:
    from litearm_vla_sim.episode import PlanningError
    from litearm_vla_sim.scene import CAM_WRIST, TABLE_TOP_Z

    if version("lerobot") != "0.4.4":
        raise ValueError("use the LeRobot 0.4.4 environment")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import write_info

    training = args.train
    total = training + args.test
    target = run / "lerobot_v3"
    traces = run / "traces"
    traces.mkdir()
    cameras = {"observation.images.wrist": CAM_WRIST, "observation.images.front": args.camera}
    state_feature = {"dtype": "float32", "shape": (8,), "names": list(contract.state_names)}
    features = {"observation.state": state_feature, "action": state_feature}
    for key in cameras:
        features[key] = {"dtype": "video", "shape": (contract.height, contract.width, 3), "names": ["height", "width", "channels"]}
    writer = LeRobotDataset.create(args.repo_id, contract.fps, features, root=target, robot_type="litearm_grip_camera",
                                   vcodec="h264", streaming_encoding=True, encoder_threads=2)
    rng = np.random.default_rng(args.seed)
    cells = split_cells()
    starts = archive_starts(args)
    records = []
    start = time.monotonic()
    try:
        with (run / "attempts.jsonl").open("x", buffering=1) as log:
            for episode in range(total):
                split = "train" if episode < training else "test"
                local_index = episode if split == "train" else episode - training
                archived = starts[split][local_index] if starts else None
                cell = tuple(archived["cell"]) if archived else cells[split][local_index % len(cells[split])]
                for attempt in range(1, 9):
                    if archived and attempt == 1:
                        x, y, _ = archived["start_xyz_m"]
                        yaw = archived["yaw_deg"]
                    else:
                        x, y, yaw = sample_position(rng, cell)
                    spec = {"episode": episode, "attempt": attempt, "split": split, "cell": list(cell),
                            "start_xyz_m": [x, y, TABLE_TOP_Z + CUBE_HALF], "yaw_deg": yaw}
                    try:
                        trace, quality = rollout(replay.model, x, y, yaw, contract)
                    except PlanningError as exc:
                        quality = {"success": False, "reason": str(exc)}
                    print(json.dumps({**spec, **quality}, allow_nan=False), file=log)
                    if quality["success"]:
                        break
                else:
                    raise RuntimeError(f"no valid sample in {split} cell {cell} after 8 attempts")
                for row, qpos in enumerate(trace["qpos"]):
                    replay.set_pose(qpos, float(trace["state"][row, 7]) / contract.gripper_span_rad)
                    images = {key: replay.image(camera, args.operator == "rear") for key, camera in cameras.items()}
                    writer.add_frame({**images, "observation.state": trace["state"][row],
                                      "action": trace["action"][row], "task": TASK})
                writer.save_episode()
                np.savez_compressed(traces / f"episode_{episode:04d}.npz", **trace)
                records.append({**spec, **quality})
                elapsed = time.monotonic() - start
                print(f"{episode + 1:03}/{total} {split} cell={cell} frames={quality['frames']} "
                      f"elapsed={elapsed:.1f}s eta={elapsed * (total / (episode + 1) - 1):.1f}s", flush=True)
    finally:
        writer.finalize()
    splits = {"train": f"0:{training}", "test": f"{training}:{total}"}
    writer.meta.info["splits"] = splits
    write_info(writer.meta.info, target)
    summary = {"evidence_kind": "mujoco_scripted_physics", "dataset": str(target), "repo_id": args.repo_id,
               "seed": args.seed, "task": TASK, "fps": contract.fps, "sim_timestep_s": replay.model.opt.timestep,
               "cube_side_m": 2 * CUBE_HALF, "operator": args.operator, "camera": args.camera,
               "camera_spec": CAMERAS[args.camera], "image_size_wh": [contract.width, contract.height], "camera_keys": cameras,
               "state_units": ["rad"] * 8, "action_units": ["rad_absolute"] * 7 + ["opening_rad"],
               "reference_contract": str(contract.reference_contract),
               "control_source": "scripted_ik_absolute_joint_targets",
               "trajectory_profile": TRAJECTORY_PROFILE,
               "preclose_opening": PRECLOSE_OPENING,
               "tool_targets": TOOL_TARGETS,
               "hand_profile": HAND_PROFILE if args.operator == "rear" else None,
               "start_manifest": str(args.start_manifest) if args.start_manifest else None,
               "gripper": {"closed_rad": 0.0, "sim_full_open_rad": contract.gripper_span_rad, "source": str(contract.gripper_constants)},
               "bounds_m": {"x": X_BOUNDS, "y": Y_BOUNDS}, "grid_xy": [NX, NY], "splits": splits,
               "success_check": "contact-free approach, bilateral grasp at lift onset, plate contact, lift >=25 mm, "
                                "pregrasp displacement <2 mm, final drift <3 mm and pose within plate",
               "total_frames": writer.meta.total_frames, "episodes": records}
    write_json(run / "collection.json", summary)
    write_json(target / "meta" / "flash_aloha_simulation.json", {key: value for key, value in summary.items()
                                                             if key != "episodes"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "collect", "plan"))
    parser.add_argument("--out", required=True, type=Path, help="fresh output directory")
    parser.add_argument("--camera", choices=CAMERAS, default="table_outward")
    parser.add_argument("--operator", choices=("rear", "none"), default="rear")
    parser.add_argument("--train", type=int, default=1)
    parser.add_argument("--test", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1123)
    parser.add_argument("--repo-id", default="local/litearm_flash_small_red_cube")
    parser.add_argument("--start-manifest", type=Path, help="use accepted archive starts in their original split cells")
    parser.add_argument("--isaac-grasp-height-offset-mm", type=float, nargs="+", default=(8, 10, 6, 12, 4, 14),
                        help="cycle grasp-pad height offsets when generating Isaac IK plans")
    parser.add_argument("--isaac-release-height-mm", type=float, default=10,
                        help="lift the Isaac release pose above the original collision-prone height")
    parser.add_argument("--sim-root", type=Path, default=SIM_PROJECT, help="litearm-vla-sim source tree")
    parser.add_argument("--arm-root", type=Path, default=ROOT.parent / "mujoco_sim_system",
                        help="litearm-mujoco source tree")
    parser.add_argument("--gripper-root", type=Path, default=ROOT.parent / "litegrip-mujoco",
                        help="litegrip-mujoco source tree")
    parser.add_argument("--reference-contract", type=Path, default=REFERENCE_CONTRACT,
                        help="trusted LiteArm LeRobot contract.py")
    parser.add_argument("--mask-model", type=Path, help="projection MJCF used by probe")
    args = parser.parse_args()
    if min(args.train, args.test) < 1:
        parser.error("both spatial splits must contain at least one episode")
    if not np.isfinite(args.isaac_grasp_height_offset_mm).all():
        parser.error("Isaac grasp height offsets must be finite")
    if not np.isfinite(args.isaac_release_height_mm) or args.isaac_release_height_mm < 0:
        parser.error("Isaac release height offset must be finite and nonnegative")
    if args.start_manifest is not None:
        args.start_manifest = args.start_manifest.expanduser().resolve()
    sim = args.sim_root.expanduser().resolve()
    arm = args.arm_root.expanduser().resolve() / "src"
    gripper = args.gripper_root.expanduser().resolve() / "src/litegrip_mujoco"
    arm_model = arm / "litearm_mujoco/assets/litearm7.xml"
    grip_model = gripper / "assets/litegrip.xml"
    reference_contract = args.reference_contract.expanduser().resolve()
    grip_constants = gripper / "constants.py"
    mask_model = (args.mask_model or sim / "isaac_usd/mjcf/litearm7_gripper.xml").expanduser().resolve()
    required = [sim / "src/litearm_vla_sim/scene.py", arm_model, grip_model, reference_contract, grip_constants]
    if args.mode == "probe":
        required.append(mask_model)
    for path in required:
        if not path.is_file():
            parser.error(f"required simulation input does not exist: {path}")

    sys.path[:0] = [str(sim / "src"), str(arm)]
    os.environ["LITEARM_SIM_MODEL"] = str(arm_model)
    os.environ["LITEGRIP_SIM_MODEL"] = str(grip_model)
    contract = CollectionContract.from_sources(reference_contract, grip_constants)
    model = build_scene(contract)
    run = args.out.resolve()
    run.mkdir(parents=True, exist_ok=False)
    if args.mode == "plan":
        plan_for_isaac(model, run, args, contract)
        return
    with mujoco.Renderer(model, width=contract.width, height=contract.height) as renderer:
        replay = Replay(model, renderer)
        if args.mode == "probe":
            probe(replay, run, args.camera, contract, mask_model)
        else:
            collect(replay, run, args, contract)


if __name__ == "__main__":
    main()
