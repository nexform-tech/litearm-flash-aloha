"""Procedural USD operator with a gripper-driven visual hand."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occlusion_masking.simulation_hand import SKIN_RGB, WRIST_ANCHOR, hand_faces, hand_surface


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_material(stage, path: str, colour, roughness: float = 0.6,
                  metallic: float = 0.0):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def _set_pose(xformable, translate=None, orient=None, scale=None):
    ops = {op.GetName(): op for op in xformable.GetOrderedXformOps()}
    if translate is not None:
        if "xformOp:translate" not in ops:
            ops["xformOp:translate"] = xformable.AddTranslateOp()
        ops["xformOp:translate"].Set(Gf.Vec3d(*map(float, translate)))
    if orient is not None:
        if "xformOp:orient" not in ops:
            ops["xformOp:orient"] = xformable.AddOrientOp()
        w, x, y, z = map(float, orient)
        ops["xformOp:orient"].Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    if scale is not None:
        if "xformOp:scale" not in ops:
            ops["xformOp:scale"] = xformable.AddScaleOp()
        ops["xformOp:scale"].Set(Gf.Vec3f(*map(float, scale)))


def quat_from_z(direction: np.ndarray) -> np.ndarray:
    d = np.asarray(direction, dtype=np.float64)
    n = np.linalg.norm(d)
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    d = d / n
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z, d), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -1.0 + 1e-9:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(z, d)
    axis /= np.linalg.norm(axis)
    angle = math.acos(dot)
    return np.concatenate([[math.cos(angle / 2.0)],
                           axis * math.sin(angle / 2.0)])


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ])


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _capsule(stage, path, a, b, radius, material):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-5:
        length = 1e-5
        d = np.array([0.0, 0.0, length])
    prim = UsdGeom.Capsule.Define(stage, path)
    prim.CreateRadiusAttr().Set(float(radius))
    prim.CreateHeightAttr().Set(max(0.001, length - 2.0 * float(radius)))
    prim.CreateAxisAttr().Set("Z")
    _set_pose(UsdGeom.Xformable(prim), translate=(a + b) / 2.0,
              orient=quat_from_z(d))
    bind(prim.GetPrim(), material)
    return prim


def _sphere(stage, path, center, radius, material, scale=(1.0, 1.0, 1.0)):
    prim = UsdGeom.Sphere.Define(stage, path)
    prim.CreateRadiusAttr().Set(float(radius))
    _set_pose(UsdGeom.Xformable(prim), translate=center, scale=scale)
    bind(prim.GetPrim(), material)
    return prim


def _cylinder(stage, path, a, b, radius, material):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a
    length = float(np.linalg.norm(d))
    prim = UsdGeom.Cylinder.Define(stage, path)
    prim.CreateRadiusAttr().Set(float(radius))
    prim.CreateHeightAttr().Set(max(0.001, length))
    prim.CreateAxisAttr().Set("Z")
    _set_pose(UsdGeom.Xformable(prim), translate=(a + b) / 2.0,
              orient=quat_from_z(d))
    bind(prim.GetPrim(), material)
    return prim


def _box(stage, path, center, size, material, orient=None):
    prim = UsdGeom.Cube.Define(stage, path)
    prim.CreateSizeAttr().Set(1.0)
    _set_pose(UsdGeom.Xformable(prim), translate=center, orient=orient, scale=size)
    bind(prim.GetPrim(), material)
    return prim


# --------------------------------------------------------------------------- #
# operator
# --------------------------------------------------------------------------- #
@dataclass
class OperatorProxy:
    """Procedural, articulated operator proxy."""

    stage: object
    root_path: str = "/World/Operator"
    shoulder: np.ndarray = None
    torso_centre: np.ndarray = None
    head_centre: np.ndarray = None
    arm_lengths: tuple = (0.30, 0.28)   # upper arm, forearm
    body_yaw_deg: float = 0.0
    grip_yaw_deg: float = 0.0

    @classmethod
    def behind_robot(cls, stage):
        """Stand behind the base (-X), reaching towards the work area (+X)."""
        return cls(stage, shoulder=(-0.23, -0.02, 0.55),
                   torso_centre=(-0.31, 0.15, 0.39),
                   head_centre=(-0.31, 0.12, 0.78),
                   body_yaw_deg=90.0, grip_yaw_deg=180.0)

    def __post_init__(self):
        if self.shoulder is None:
            self.shoulder = np.array([0.63, 0.38, 0.52])
        if self.torso_centre is None:
            self.torso_centre = np.array([0.63, 0.38, 0.30])
        if self.head_centre is None:
            self.head_centre = np.array([0.65, 0.40, 0.66])
        self.root = UsdGeom.Xform.Define(self.stage, self.root_path)
        self.skin = make_material(self.stage, self.root_path + "/Skin", SKIN_RGB, 0.54)
        self.shirt = make_material(self.stage, self.root_path + "/Shirt",
                                   (0.10, 0.16, 0.28), 0.75)
        self.trousers = make_material(self.stage, self.root_path + "/Trousers",
                                      (0.12, 0.12, 0.15), 0.8)
        self.hair = make_material(self.stage, self.root_path + "/Hair",
                                  (0.045, 0.032, 0.025), 0.65)
        self.hand = UsdGeom.Xform.Define(self.stage, self.root_path + "/hand")
        self._build_hand()
        self._build_arm()
        self._build_body()
        self.paths = [str(p.GetPath()) for p in Usd.PrimRange(self.root.GetPrim())]
        self.leaf_paths = [str(p.GetPath()) for p in Usd.PrimRange(self.root.GetPrim())
                           if p.IsA(UsdGeom.Gprim)]
        self.group_paths = {
            "hand": self.root_path + "/hand",
            "upper_arm": self.root_path + "/upper_arm",
            "forearm": self.root_path + "/forearm",
            "torso": self.root_path + "/torso",
            "head": self.root_path + "/head",
            "pelvis": self.root_path + "/pelvis",
            "leg_left_upper": self.root_path + "/leg_left_upper",
            "leg_left_lower": self.root_path + "/leg_left_lower",
            "leg_right_upper": self.root_path + "/leg_right_upper",
            "leg_right_lower": self.root_path + "/leg_right_lower",
            "neck": self.root_path + "/neck",
            "hair": self.root_path + "/hair",
        }

    # -- hand -------------------------------------------------------------
    def _build_hand(self):
        mesh = UsdGeom.Mesh.Define(self.stage, self.root_path + "/hand/skin")
        faces = hand_faces()
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        self.hand_points = mesh.CreatePointsAttr()
        self.hand_normals = mesh.CreateNormalsAttr()
        self.hand_extent = mesh.CreateExtentAttr()
        self.hand_opening = None
        self._pose_hand(1.0)
        bind(mesh.GetPrim(), self.skin)

    def _pose_hand(self, opening):
        if opening == self.hand_opening:
            return
        points, normals = hand_surface(opening)
        self.hand_points.Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        self.hand_normals.Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        self.hand_extent.Set(Vt.Vec3fArray([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))]))
        self.hand_opening = opening

    # -- arm --------------------------------------------------------------
    def _build_arm(self):
        self.upper = UsdGeom.Capsule.Define(self.stage, self.root_path + "/upper_arm")
        self.fore = UsdGeom.Capsule.Define(self.stage, self.root_path + "/forearm")
        for prim, radius in ((self.upper, 0.045), (self.fore, 0.034)):
            prim.CreateRadiusAttr().Set(radius)
            prim.CreateHeightAttr().Set(0.20)
            prim.CreateAxisAttr().Set("Z")
            bind(prim.GetPrim(), self.skin)
        self.shoulder_sphere = _sphere(
            self.stage, self.root_path + "/shoulder", self.shoulder, 0.060, self.skin)
        self.elbow_sphere = _sphere(
            self.stage, self.root_path + "/elbow", self.shoulder, 0.038, self.skin)
        # shirt sleeve over the upper arm near the shoulder
        self.sleeve = UsdGeom.Capsule.Define(self.stage, self.root_path + "/sleeve")
        self.sleeve.CreateRadiusAttr().Set(0.058)
        self.sleeve.CreateHeightAttr().Set(0.10)
        self.sleeve.CreateAxisAttr().Set("Z")
        bind(self.sleeve.GetPrim(), self.shirt)

    def _pose_capsule(self, prim, a, b, radius):
        a = np.asarray(a, float); b = np.asarray(b, float)
        d = b - a; length = float(np.linalg.norm(d))
        prim.CreateHeightAttr().Set(max(0.001, length - 2.0 * radius))
        _set_pose(UsdGeom.Xformable(prim), translate=(a + b) / 2.0,
                  orient=quat_from_z(d))

    def _solve_elbow(self, wrist):
        S = np.asarray(self.shoulder, float)
        W = np.asarray(wrist, float)
        L1, L2 = self.arm_lengths
        d = W - S
        D = float(np.linalg.norm(d))
        if D < 1e-5:
            return S + np.array([0.0, 0.0, -L1])
        D = min(D, (L1 + L2) * 0.995)
        dirv = d / max(1e-9, np.linalg.norm(d))
        a = (L1 * L1 - L2 * L2 + D * D) / (2.0 * D)
        h = math.sqrt(max(0.0, L1 * L1 - a * a))
        pole = np.array([0.0, 0.0, -1.0]) + np.array([0.0, -0.25, 0.0])
        n = pole - np.dot(pole, dirv) * dirv
        if np.linalg.norm(n) < 1e-6:
            n = np.array([1.0, 0.0, 0.0])
        n /= np.linalg.norm(n)
        return S + a * dirv + h * n

    def _update_arm(self, wrist):
        S = np.asarray(self.shoulder, float)
        W = np.asarray(wrist, float)
        E = self._solve_elbow(W)
        self._pose_capsule(self.upper, S, E, 0.045)
        self._pose_capsule(self.fore, E, W, 0.034)
        _set_pose(UsdGeom.Xformable(self.shoulder_sphere), translate=S)
        _set_pose(UsdGeom.Xformable(self.elbow_sphere), translate=E)
        # sleeve covers the proximal half of the upper arm
        mid = S + 0.38 * (E - S)
        self._pose_capsule(self.sleeve, S, mid, 0.058)

    # -- body -------------------------------------------------------------
    def _build_body(self):
        c = np.asarray(self.torso_centre, float)
        # group prim so the conservative mask still has one torso path
        UsdGeom.Xform.Define(self.stage, self.root_path + "/torso")
        _sphere(self.stage, self.root_path + "/torso/chest",
                c + np.array([0.0, 0.0, 0.12]), 1.0, self.shirt,
                scale=(0.19, 0.135, 0.22))
        _sphere(self.stage, self.root_path + "/torso/abdomen",
                c + np.array([0.0, 0.0, -0.08]), 1.0, self.shirt,
                scale=(0.15, 0.115, 0.16))
        _sphere(self.stage, self.root_path + "/torso/shoulder_left",
                c + np.array([0.17, 0.0, 0.16]), 0.070, self.shirt)
        _sphere(self.stage, self.root_path + "/torso/shoulder_right",
                c + np.array([-0.17, 0.0, 0.16]), 0.070, self.shirt)
        _box(self.stage, self.root_path + "/pelvis",
             c + np.array([0.0, 0.0, -0.28]), (0.30, 0.22, 0.22), self.trousers)
        # legs
        for side, dx in (("left", 0.075), ("right", -0.075)):
            hip = c + np.array([dx, 0.0, -0.34])
            knee = c + np.array([dx * 1.05, 0.02, -0.62])
            ankle = c + np.array([dx * 1.10, 0.03, -0.90])
            _capsule(self.stage, f"{self.root_path}/leg_{side}_upper",
                     hip, knee, 0.060, self.trousers)
            _capsule(self.stage, f"{self.root_path}/leg_{side}_lower",
                     knee, ankle, 0.045, self.trousers)
        # neck + head
        neck_base = c + np.array([0.02, 0.02, 0.28])
        neck_top = c + np.array([0.02, 0.02, 0.36])
        _cylinder(self.stage, self.root_path + "/neck", neck_base, neck_top,
                  0.042, self.skin)
        h = np.asarray(self.head_centre, float)
        _sphere(self.stage, self.root_path + "/head", h, 1.0, self.skin,
                scale=(0.105, 0.105, 0.125))
        # hair: back/top cap
        _sphere(self.stage, self.root_path + "/hair",
                h + np.array([-0.012, 0.018, 0.022]), 1.0, self.hair,
                scale=(0.108, 0.108, 0.115))
        if self.body_yaw_deg:
            rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), self.body_yaw_deg)
            pivot = Gf.Vec3d(*c)
            transform = Gf.Matrix4d(1.0).SetRotate(rotation)
            transform.SetTranslateOnly(pivot - rotation.TransformDir(pivot))
            for part in self.root.GetPrim().GetChildren():
                if part.GetName() in ("torso", "pelvis", "neck", "head", "hair") or part.GetName().startswith("leg_"):
                    xf = UsdGeom.Xformable(part)
                    ops = xf.GetOrderedXformOps()
                    yaw = xf.AddTransformOp(opSuffix="bodyYaw")
                    yaw.Set(transform)
                    xf.SetXformOpOrder([yaw, *ops])

    # -- public -----------------------------------------------------------
    def set_gripper_pose(self, position, quaternion_wxyz, opening):
        position = np.asarray(position, float).reshape(3)
        if self.grip_yaw_deg:
            half_angle = math.radians(self.grip_yaw_deg) / 2.0
            quaternion_wxyz = quat_mul(quaternion_wxyz, (math.cos(half_angle), 0, 0, math.sin(half_angle)))
        _set_pose(UsdGeom.Xformable(self.hand), translate=position,
                  orient=quaternion_wxyz)
        self._pose_hand(opening)
        # wrist point in the hand/gripper frame
        w, x, y, z = quaternion_wxyz
        R = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
        ])
        wrist = position + R @ WRIST_ANCHOR
        self._update_arm(wrist)
        return float(np.linalg.norm(wrist - self.shoulder))

    def set_visible(self, visible: bool):
        imageable = UsdGeom.Imageable(self.root.GetPrim())
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()


__all__ = ["OperatorProxy", "make_material", "quat_from_z"]
