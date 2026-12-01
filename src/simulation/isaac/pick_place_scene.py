"""Build the shared Isaac Sim pick-and-place scene and read its cameras."""
from __future__ import annotations

import math
from pathlib import Path

from .build_dataset import (
    GRIP, OBJECT, ROBOT, WRIST, CameraSensor, RtxCamera, app, app_utils,
    hide_tcp_guides, label, local_look_at, rep, stage_utils,
)
import numpy as np
from .operator_proxy import OperatorProxy, _set_pose, bind, make_material
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

CUBE = "/World/FlashSmallRedCube"
GEOMETRY = "/litearm7_pick_place/Geometry"
PLATE = f"{GEOMETRY}/plate"
PHYSICS_FPS = 120
FINGERS = [f"{GRIP}/grip_finger_{side}" for side in ("right", "left")]
JAW_DRIVE_DAMPING_N_S_PER_M = 18.0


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


def setup_stage(plan: dict, probe: bool, usd: Path, physics_only: bool):
    ok, stage = stage_utils.open_stage(str(usd))
    if not ok:
        raise RuntimeError(f"failed to open {usd}")
    stage.SetEditTarget(stage.GetSessionLayer())
    hide_tcp_guides(stage)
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
    PhysxSchema.PhysxContactReportAPI.Apply(cube_prim).CreateThresholdAttr(0.0)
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
    operator = None if physics_only else OperatorProxy.behind_robot(stage)
    if operator:
        for path in operator.leaf_paths:
            label(path, "operator")
    paths = {"wrist": WRIST, "front": add_camera(stage, "front", plan["camera_spec"])}
    if probe:
        paths["legacy"] = add_camera(stage, "legacy", plan["baseline_camera_spec"])
    annotators = ["rgb", "semantic_segmentation"] if probe else ["rgb"]
    width, height = plan["frame_size_wh"]
    sensors = {} if physics_only else {
        name: CameraSensor(RtxCamera(path), resolution=(height, width), annotators=annotators)
        for name, path in paths.items()
    }
    rep.orchestrator.set_capture_on_play(False)
    app_utils.play(commit=True)
    for _ in range(6):
        app.update()
    return stage, paths, sensors, operator


def pull_image(sensor, width, height) -> np.ndarray:
    rgb, _ = sensor.get_data("rgb")
    if rgb is None:
        raise RuntimeError("Isaac camera did not return RGB")
    return rgb.numpy().reshape(height, width, 3)
