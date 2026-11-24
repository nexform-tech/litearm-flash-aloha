"""Flash ALOHA / ALOHA Lightning masking, ported to the LiteArm single-arm rig.

The upstream repository defines every mask as data: one YAML file declares the
calibration of a physical setup (cameras, arm model, links) and each strategy as
a list of operations.  This module keeps that data model and the upstream
projection maths:

* ``project`` corners are metres in a frame located at a link, using the axes of
  that arm's base.  Upstream only consumes the forward-kinematics *translation*
  of the link; ``full_pose=True`` is a local extension that also uses its
  rotation (see ``isaac/compare_flash_aloha_projection.py``).
* Intrinsics are stored at ``calibration.image_size`` and rescaled to whatever
  image is being masked, so masks are resolution independent.
* The same :class:`FlashAlohaMasker` is called by training and deployment; the
  checkpoint stores :meth:`FlashAlohaMasker.contract` and deployment refuses a
  different strategy or calibration.
* Every image is masked from that observation's own joint state.  Recordings are
  never masked.

The upstream ARX5 URDF is replaced by the LiteArm MJCF (``links`` still names the
frames); :class:`MujocoArm` supplies forward kinematics from the same model the
simulator uses.  Everything else follows ``src/utils/masking.py`` and
``src/config/masking_config.py`` in flash-aloha.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml

FRAMES = ("base", "wrist", "end_effector")
OPERATIONS = ("project", "region", "blank", "zero")
ENVIRONMENT_VARIABLE = "FLASH_ALOHA_MASKING_CONFIG"


# --------------------------------------------------------------------------- #
# Forward kinematics
# --------------------------------------------------------------------------- #
class MujocoArm:
    """Forward kinematics from the LiteArm MJCF used by the MuJoCo simulator.

    MuJoCo is imported lazily: masks that only use ``region``/``blank``/``zero``
    do not need it.
    """

    def __init__(self, model_path: str | Path, links: Mapping[str, str],
                 base_link: str = "base_link"):
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Projected Flash ALOHA masks need mujoco. Install it in the "
                "project environment (it is already used by litearm-vla-sim)."
            ) from exc
        self._mujoco = mujoco
        self.model_path = Path(model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.links = dict(links)
        self.base_link = base_link
        self._ids = {}
        for name, body in {"base": base_link, **self.links}.items():
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
            if body_id < 0:
                raise ValueError(f"body {body!r} is not in {self.model_path}")
            self._ids[name] = body_id
        self._base_id = self._ids["base"]

    @property
    def joints_per_arm(self) -> int:
        return int(self.model.nq) - 2  # two coupled gripper slides

    def pose(self, qpos: Sequence[float], frame: str) -> np.ndarray:
        """4x4 pose of ``frame`` in the arm base frame for one joint state."""
        if frame not in self._ids:
            raise ValueError(f"unknown frame {frame!r}; known: {sorted(self._ids)}")
        values = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if values.size < 7:
            raise ValueError(f"expected at least 7 joints, got {values.size}")
        mj = self._mujoco
        self.data.qpos[:7] = values[:7]
        if self.model.nq >= 9:
            # The polygon frame does not need the fingers; keep them at rest.
            self.data.qpos[7:9] = 0.0
        mj.mj_kinematics(self.model, self.data)
        base = self.data.xpos[self._base_id]
        base_R = self.data.xmat[self._base_id].reshape(3, 3)
        body_id = self._ids[frame]
        T = np.eye(4)
        T[:3, :3] = base_R.T @ self.data.xmat[body_id].reshape(3, 3)
        T[:3, 3] = base_R.T @ (self.data.xpos[body_id] - base)
        return T


class StubArm:
    """Minimal FK used by tests: a fixed translation per frame."""

    def __init__(self, translations: Mapping[str, Sequence[float]] | None = None,
                 rotations: Mapping[str, np.ndarray] | None = None):
        self.translations = {name: np.asarray(value, dtype=np.float64).reshape(3)
                             for name, value in (translations or {}).items()}
        self.rotations = {name: np.asarray(value, dtype=np.float64).reshape(3, 3)
                          for name, value in (rotations or {}).items()}

    def pose(self, qpos: Sequence[float], frame: str) -> np.ndarray:
        T = np.eye(4)
        T[:3, 3] = self.translations.get(frame, np.zeros(3))
        if frame in self.rotations:
            T[:3, :3] = self.rotations[frame]
        return T

    @property
    def joints_per_arm(self) -> int:
        return 7


# --------------------------------------------------------------------------- #
# Configuration (same schema as flash-aloha's masking.yaml)
# --------------------------------------------------------------------------- #
def masking_config_path(path: str | Path | None = None) -> Path:
    import os
    value = path or os.environ.get(ENVIRONMENT_VARIABLE)
    if not value:
        raise ValueError(f"No masking config given (pass a path or set {ENVIRONMENT_VARIABLE})")
    return Path(value).expanduser().resolve()


def _fail(source, message):
    raise ValueError(f"{source}: {message}")


def _keys(source, where, mapping, required, optional=()):
    if not isinstance(mapping, dict):
        _fail(source, f"{where} must be a mapping")
    unknown = set(mapping) - set(required) - set(optional)
    missing = set(required) - set(mapping)
    if unknown or missing:
        _fail(source, f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")


def _interval(source, where, value):
    if (not isinstance(value, list) or len(value) != 2
            or not all(type(v) in (int, float) for v in value)
            or not 0 <= value[0] < value[1] <= 1):
        _fail(source, f"{where} must be [start, stop] image fractions with 0 <= start < stop <= 1")


def _validate_operation(source, where, operation, calibrated):
    if (not isinstance(operation, dict) or len(operation) != 1
            or next(iter(operation)) not in OPERATIONS):
        _fail(source, f"{where} must be one of {OPERATIONS}")
    kind, body = next(iter(operation.items()))
    if kind == "project":
        _keys(source, where, body, ("camera", "frame", "arm", "corners"))
        if body["camera"] not in ("overhead", "wrist") or body["frame"] not in FRAMES \
                or body["arm"] not in ("self", "other"):
            _fail(source, f"{where}: camera is overhead|wrist, frame is one of {FRAMES}, "
                          "arm is self|other")
        corners = body["corners"]
        if (not isinstance(corners, list) or len(corners) < 3 or any(
                not isinstance(c, list) or len(c) != 3
                or not all(type(v) in (int, float) for v in c) for c in corners)):
            _fail(source, f"{where}: corners must be at least three [x, y, z] points in metres")
        if not calibrated:
            _fail(source, f"{where}: projected masks need a calibration section")
    elif kind == "region":
        _keys(source, where, body, ("camera", "x", "y"))
        _interval(source, f"{where}.x", body["x"])
        _interval(source, f"{where}.y", body["y"])
    elif kind == "blank":
        if not isinstance(body, str):
            _fail(source, f"{where}: blank names wrist, overhead or one camera")
    elif body != "proprioception":
        _fail(source, f"{where}: zero supports only proprioception")


def load_masking_config(path: str | Path | None = None) -> dict:
    """The validated document, with ``source`` and absolute calibration paths."""
    source = masking_config_path(path)
    if not source or not source.is_file():
        raise FileNotFoundError(
            f"Masking config not found: {source} (set {ENVIRONMENT_VARIABLE} or pass a path)")
    document = yaml.safe_load(source.read_text()) or {}
    _keys(source, "masking config", document, ("strategies",), ("calibration", "definitions"))
    calibration = document.get("calibration")
    if calibration is not None:
        _keys(source, "calibration", calibration,
              ("image_size", "model", "links", "overhead_camera", "arms"), ("joints_per_arm",))
        size = calibration["image_size"]
        if not isinstance(size, list) or len(size) != 2 \
                or not all(type(v) is int and v > 0 for v in size):
            _fail(source, "calibration.image_size must be [width, height] in pixels")
        _keys(source, "calibration.links", calibration["links"], ("wrist", "end_effector"),
              ("base",))
        _keys(source, "calibration.overhead_camera", calibration["overhead_camera"],
              ("name", "intrinsics"))
        arms = calibration["arms"]
        if not isinstance(arms, dict) or not arms:
            _fail(source, "calibration.arms must name at least one arm")
        if len(arms) != 1:
            _fail(source, "the LiteArm port supports exactly one arm (single-arm setup)")
        for name, arm in arms.items():
            _keys(source, f"calibration.arms.{name}", arm,
                  ("wrist_camera", "intrinsics", "camera_on_end_effector", "base_in_overhead"),
                  ("mirror_y",))
            if type(arm.get("mirror_y", False)) is not bool:
                _fail(source, f"calibration.arms.{name}.mirror_y must be a boolean")
        joints = calibration.get("joints_per_arm", 7)
        if type(joints) is not int or joints <= 0:
            _fail(source, "calibration.joints_per_arm must be a positive integer")

        def resolve(value):
            file = Path(value).expanduser()
            return str(file if file.is_absolute() else (source.parent / file).resolve())

        calibration["model"] = resolve(calibration["model"])
        calibration["overhead_camera"]["intrinsics"] = resolve(
            calibration["overhead_camera"]["intrinsics"])
        for arm in arms.values():
            for key in ("intrinsics", "camera_on_end_effector", "base_in_overhead"):
                arm[key] = resolve(arm[key])
    strategies = document["strategies"]
    if not isinstance(strategies, dict) or not strategies:
        _fail(source, "strategies must define at least one named strategy")
    for name, operations in strategies.items():
        if not isinstance(name, str) or not isinstance(operations, list) or not operations:
            _fail(source, f"strategies.{name} must be a non-empty list of operations")
        for index, operation in enumerate(operations):
            _validate_operation(source, f"strategies.{name}[{index}]", operation,
                                calibration is not None)
    document["source"] = str(source)
    return document


def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Masker
# --------------------------------------------------------------------------- #
def _unpack_npy(path):
    loaded = np.load(path, allow_pickle=True)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        files = loaded.files
        value = loaded[files[0]] if len(files) == 1 else {
            name: loaded[name] for name in files}
        loaded.close()
    else:
        value = loaded
    if isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
        value = value.item()
    return value


def _load_matrix(path, key: str = "average_transform") -> np.ndarray:
    value = _unpack_npy(path)
    if isinstance(value, Mapping):
        value = value.get(key, next(iter(value.values())))
    return np.asarray(value, dtype=np.float64).reshape(4, 4)


def _load_intrinsics(path) -> np.ndarray:
    value = _unpack_npy(path)
    if isinstance(value, Mapping):
        value = value.get("camera_matrix", next(iter(value.values())))
    return np.asarray(value, dtype=np.float64).reshape(3, 3)


def project_points(points_camera: np.ndarray, camera_matrix: np.ndarray,
                   limit: float = 3000.0) -> np.ndarray:
    """Pinhole projection of camera-frame points (N, 3) to int32 pixels (N, 2)."""
    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3).copy()
    points[:, 2] = np.clip(points[:, 2], 0.01, np.inf)
    u = camera_matrix[0, 0] * points[:, 0] / points[:, 2] \
        + camera_matrix[0, 1] * points[:, 1] / points[:, 2] + camera_matrix[0, 2]
    v = camera_matrix[1, 1] * points[:, 1] / points[:, 2] + camera_matrix[1, 2]
    uv = np.stack([u, v], axis=1)
    return np.clip(uv, -limit, limit).round().astype(np.int32)


@dataclass
class FlashAlohaMasker:
    """Apply a Flash ALOHA strategy to named camera images and qpos."""

    strategy: str | None
    config_path: str | Path | None = None
    full_pose: bool = False
    arm: Any | None = None
    calibrate: bool = True
    _document: dict = field(default_factory=dict, init=False, repr=False)
    _operations: list = field(default_factory=list, init=False, repr=False)
    _calibration: dict = field(default_factory=dict, init=False, repr=False)
    _setup: dict | None = field(default=None, init=False, repr=False)
    arm_name: str = field(default="", init=False)
    overhead_camera: str = field(default="", init=False)
    wrist_camera: str = field(default="", init=False)

    def __post_init__(self) -> None:
        if self.strategy is None:
            return
        document = load_masking_config(self.config_path)
        if self.strategy not in document["strategies"]:
            raise ValueError(
                f"Unknown masking strategy: {self.strategy!r} (defined in "
                f"{document['source']}: {', '.join(document['strategies'])})")
        self._document = document
        self._operations = list(document["strategies"][self.strategy])
        self._setup = document.get("calibration")
        if self._setup is not None:
            self.arm_name = next(iter(self._setup["arms"]))
            self.overhead_camera = self._setup["overhead_camera"]["name"]
            self.wrist_camera = self._setup["arms"][self.arm_name]["wrist_camera"]
            if self.calibrate:
                self._load_calibration()
                if self.arm is None:
                    self.arm = MujocoArm(
                        self._setup["model"], self._setup["links"],
                        base_link=self._setup["links"].get("base", "base_link"))

    # -- configuration ----------------------------------------------------- #
    def _load_calibration(self) -> None:
        arm = self._setup["arms"][self.arm_name]
        self._calibration = {
            "overhead": _load_intrinsics(self._setup["overhead_camera"]["intrinsics"]),
            "wrist": _load_intrinsics(arm["intrinsics"]),
            "T_ee_camera": _load_matrix(arm["camera_on_end_effector"]),
            "T_cam_base": _load_matrix(arm["base_in_overhead"]),
            "mirror_y": bool(arm.get("mirror_y", False)),
        }

    @property
    def operations(self) -> list:
        """The strategy's operations as loaded.

        Editing a ``project`` operation's corners in place changes the mask; the
        upstream masking tuner uses the same mechanism.  Training and deployment
        never edit them.
        """
        return self._operations

    @property
    def cameras(self) -> tuple[str, ...]:
        return (self.wrist_camera, self.overhead_camera)

    @property
    def is_projected(self) -> bool:
        return any("project" in operation for operation in self._operations)

    @property
    def masks_proprioception(self) -> bool:
        return any(operation.get("zero") == "proprioception" for operation in self._operations)

    def contract(self) -> dict | None:
        """The digest a checkpoint stores; deployment must rebuild the same one."""
        if self.strategy is None:
            return None
        content = {"strategy": self.strategy, "operations": self._operations,
                   "full_pose": bool(self.full_pose)}
        if self.is_projected:
            calibration = self._setup
            arm = calibration["arms"][self.arm_name]
            content["calibration"] = {
                "image_size": calibration["image_size"],
                "links": calibration["links"],
                "joints_per_arm": calibration.get("joints_per_arm", 7),
                "model": _file_digest(calibration["model"]),
                "overhead_camera": {
                    "name": calibration["overhead_camera"]["name"],
                    "intrinsics": _file_digest(calibration["overhead_camera"]["intrinsics"]),
                },
                "arm": {
                    "wrist_camera": arm["wrist_camera"],
                    "mirror_y": bool(arm.get("mirror_y", False)),
                    **{key: _file_digest(arm[key]) for key in
                       ("intrinsics", "camera_on_end_effector", "base_in_overhead")},
                },
            }
        digest = hashlib.sha256(
            json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return {"strategy": self.strategy, "sha256": digest}

    # -- geometry ---------------------------------------------------------- #
    def _joints(self, qpos) -> np.ndarray:
        values = np.asarray(qpos, dtype=np.float64).reshape(-1)
        joints = int(self._setup.get("joints_per_arm", 7))
        if values.size < joints:
            raise ValueError(f"masking strategy {self.strategy!r} needs {joints} joint values; "
                             f"got {values.size}")
        return values[:joints]

    def _frame_in_base(self, qpos, frame: str) -> np.ndarray:
        """The link frame in the arm base: paper mode uses only its translation."""
        if frame == "base":
            return np.eye(4)
        pose = np.asarray(self.arm.pose(self._joints(qpos), frame), dtype=np.float64)
        if self.full_pose:
            return pose.copy()
        T = np.eye(4)
        T[:3, 3] = pose[:3, 3]
        return T

    def _scale_intrinsics(self, matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        width, height = self._setup["image_size"]
        return np.diag([size[0] / width, size[1] / height, 1.0]) @ matrix

    def _pixel_limit(self, size: tuple[int, int]) -> float:
        return 3000.0 * max(1.0, size[0] / self._setup["image_size"][0])

    def _project_operation(self, operation: Mapping[str, Any], qpos,
                           size: tuple[int, int]) -> dict[str, list[np.ndarray]]:
        body = operation["project"]
        if body["arm"] == "other":
            return {}  # single-arm setup: no "other" arm, as upstream does
        corners = np.asarray(body["corners"], dtype=np.float32).astype(np.float64)
        if self._calibration.get("mirror_y", False):
            corners[:, 1] *= -1.0
        points = self._frame_in_base(qpos, body["frame"]) @ np.vstack(
            [corners.T, np.ones(len(corners))])
        if body["camera"] == "overhead":
            camera = self.overhead_camera
            matrix = self._calibration["overhead"]
            points = self._calibration["T_cam_base"] @ points
        elif body["camera"] == "wrist":
            camera = self.wrist_camera
            matrix = self._calibration["wrist"]
            T_base_ee = np.asarray(self.arm.pose(self._joints(qpos), "end_effector"))
            T_base_camera = T_base_ee @ self._calibration["T_ee_camera"]
            points = np.linalg.inv(T_base_camera) @ points
        else:  # pragma: no cover - validated earlier
            raise ValueError(body["camera"])
        polygon = project_points(points[:3].T,
                                 self._scale_intrinsics(matrix, size),
                                 self._pixel_limit(size))
        return {camera: [polygon]}

    def polygons(self, qpos, camera: str, size: tuple[int, int]) -> list[np.ndarray]:
        result = []
        for operation in self._operations:
            if "project" in operation:
                result.extend(self._project_operation(operation, qpos, size).get(camera, []))
        return result

    # -- application ------------------------------------------------------- #
    def render_masks(self, qpos, shapes: Mapping[str, tuple[int, int]]) -> dict[str, np.ndarray]:
        """Binary uint8 masks (255 = masked) for ``{camera: (width, height)}``."""
        masks = {name: np.zeros((height, width), dtype=np.uint8)
                 for name, (width, height) in shapes.items()}
        for operation in self._operations:
            if "project" in operation:
                for size in set(shapes.values()):
                    for name, polygons in self._project_operation(operation, qpos, size).items():
                        if name in shapes and shapes[name] == size:
                            for polygon in polygons:
                                cv2.fillPoly(masks[name], [polygon.reshape(-1, 1, 2)], 255)
            elif "region" in operation:
                region = operation["region"]
                for name in self._camera_names(region["camera"]):
                    if name not in shapes:
                        continue
                    height, width = shapes[name][1], shapes[name][0]
                    x0, x1 = (int(round(v * width)) for v in region["x"])
                    y0, y1 = (int(round(v * height)) for v in region["y"])
                    masks[name][max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = 255
            elif "blank" in operation:
                for name in self._camera_names(operation["blank"]):
                    if name in masks:
                        masks[name][:] = 255
        return masks

    def _camera_names(self, reference: str) -> list[str]:
        if reference == "overhead":
            return [self.overhead_camera]
        if reference == "wrist":
            return [self.wrist_camera]
        return [reference]

    def mask(self, images: Mapping[str, np.ndarray], qpos
             ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Masked copies of ``{camera: HWC uint8}`` and qpos; inputs are not modified."""
        if not self._operations:
            return dict(images), np.asarray(qpos).copy()
        shapes = {name: (image.shape[1], image.shape[0]) for name, image in images.items()}
        masks = self.render_masks(qpos, shapes)
        out = {}
        for name, image in images.items():
            image = np.asarray(image)
            mask = masks.get(name)
            if mask is None or not mask.any():
                out[name] = image.copy()
            else:
                copy = np.array(image, copy=True, order="C")
                copy[mask > 0] = 0
                out[name] = copy
        qpos_out = np.asarray(qpos).copy()
        if self.masks_proprioception:
            qpos_out = np.zeros_like(qpos_out)
        return out, qpos_out

    def link_pixels(self, qpos, size: tuple[int, int], frame: str = "wrist"
                    ) -> tuple[int, int]:
        """The link origin in overhead pixels; used to check a calibration."""
        matrix = self._scale_intrinsics(self._calibration["overhead"], size)
        point = self._calibration["T_cam_base"] @ self._frame_in_base(qpos, frame)[:, 3]
        return tuple(int(v) for v in project_points(point[:3].reshape(1, 3), matrix)[0])


def require_masking_contract(saved: Mapping[str, Any] | None, masker: FlashAlohaMasker
                             ) -> dict | None:
    """Fail unless the checkpoint's saved mask is the one this config would apply."""
    current = masker.contract()
    if saved is None:
        if current is not None:
            raise ValueError("checkpoint has no masking contract but the strategy is set")
        return None
    if current is None:
        raise ValueError("checkpoint stores a masking contract but no strategy was selected")
    if dict(saved) != current:
        raise ValueError(
            f"Masking contract mismatch for strategy {masker.strategy!r}: the masking "
            "config or calibration differs from the one the checkpoint was trained with")
    return current


__all__ = [
    "FlashAlohaMasker", "MujocoArm", "StubArm", "load_masking_config",
    "project_points", "require_masking_contract",
]
