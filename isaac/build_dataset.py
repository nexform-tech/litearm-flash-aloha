"""Headless USD scene utilities shared by Flash ALOHA renderers."""
from __future__ import annotations

import math
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import numpy as np
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.semantics as sem
import isaacsim.core.experimental.prims as prims
import omni.replicator.core as rep
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
from pxr import UsdGeom, Usd, Gf

ROOT = Path(__file__).resolve().parents[1]
SIM_ROOT = ROOT.parent / "litearm-vla-sim"
USD = SIM_ROOT / "isaac_usd/litearm7_pick_place.usd"
BASE = "/litearm7_pick_place/cam_base"
GRIP = "/litearm7_pick_place/Geometry/base_link/Link1/Link2/Link3/Link4/Link5/Link6/Link7/grip_base_link"
WRIST = GRIP + "/cam_wrist"
ROBOT = "/litearm7_pick_place/Geometry/base_link"
OBJECT = "/litearm7_pick_place/Geometry/object"
GRIP_CLOSED = 0.042726


def hide_tcp_guides(stage):
    """Hide visual references at the gripper mount in the capture layer.

    Keep these names in sync with ``occlusion_masking.simulation.visibility``.
    """
    flange = GRIP.rsplit("/", 1)[0]
    for name in ("ee_vis", "tcp"):
        guide = UsdGeom.Imageable(stage.GetPrimAtPath(f"{flange}/{name}"))
        if guide:
            guide.MakeInvisible()


def usd_world(prim):
    # Gf.Matrix4d is row-vector convention: translation lives in the last row.
    # Transpose to the column-vector convention used by the rest of the code.
    M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(M, dtype=np.float64).reshape(4, 4).T

def camera_intrinsics(prim, width, height):
    cam = UsdGeom.Camera(prim)
    focal = float(cam.GetFocalLengthAttr().Get())
    va = float(cam.GetVerticalApertureAttr().Get())
    fovy = 2.0 * math.atan(va / (2.0 * focal))
    f = (height / 2.0) / math.tan(fovy / 2.0)
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
    return K, fovy

def quat_from_matrix(R):
    m = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s; x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s; x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s; z = 0.25 * s
    return np.array([w, x, y, z])

def local_look_at(pos, target, up=(0.0, 0.0, 1.0)):
    pos = np.asarray(pos, float); target = np.asarray(target, float)
    forward = target - pos; forward /= np.linalg.norm(forward)
    z = -forward
    x = np.cross(np.asarray(up, float), z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return quat_from_matrix(np.stack([x, y, z], axis=1))

def label(path, name):
    sem.add_labels(str(path), labels=name)

def add_external_camera(stage, path, position, target, focal_length=18.97119140625):
    cam = UsdGeom.Camera.Define(stage, path)
    xf = UsdGeom.Xformable(cam)
    xf.AddTranslateOp().Set(Gf.Vec3d(*position))
    q = local_look_at(position, target)
    xf.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    cam.CreateFocalLengthAttr().Set(focal_length)
    cam.CreateHorizontalApertureAttr().Set(20.954999923706055)
    cam.CreateVerticalApertureAttr().Set(15.7162504196167)
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.005, 100.0))
    cam.GetExposureAttr().Set(-3.0)
