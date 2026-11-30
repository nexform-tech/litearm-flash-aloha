"""Build, render, and calibrate the LiteArm MuJoCo pick-and-place scene."""
from __future__ import annotations

import json
import os
import runpy
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from .._paths import ROOT
from .hand import SKIN_RGB, WRIST_ANCHOR, hand_faces, hand_surface

SIM_PROJECT = ROOT.parent / "litearm-vla-sim"
REFERENCE_CONTRACT = ROOT.parent / "lerobot_robot_litearm/src/lerobot_robot_litearm/_hardware/contract.py"
SUBSTEPS = 40
CUBE_HALF = 0.012
REFERENCE_GROUP = 4
OPERATOR_GROUP = 5
HAND_MESH = "operator_hand_skin"
HAND_YAW_QUAT = np.array([0.0, 0.0, 0.0, 1.0])
SHOULDER = np.array([-0.175, -0.12, 0.53])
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


def reset_scene(sim, joints: np.ndarray, object_position_m, yaw_deg: float) -> int:
    sim.data.qpos[:7] = joints
    sim.command(joints, 1.0)
    object_address = int(sim.model.joint("object_free").qposadr[0])
    half_yaw = np.deg2rad(yaw_deg) / 2
    sim.data.qpos[object_address:object_address + 7] = (
        *object_position_m, np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw),
    )
    mujoco.mj_forward(sim.model, sim.data)
    for _ in range(240):
        sim._step_once()
    return object_address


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
    with path.open("x") as handle:
        json.dump({"calibration": calibration, "strategies": source["strategies"]},
                  handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path
