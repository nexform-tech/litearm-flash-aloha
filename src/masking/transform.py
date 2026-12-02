"""Configurable geometric / fixed-region masking.

The design mirrors the Flash ALOHA masking module, but is trimmed to the
single-arm case and made easier to test:

* ``ProjectPolygon`` follows a link through forward kinematics and projects a
  metre-space polygon into a camera (the "geometric" mask);
* ``FixedRegion`` masks a rectangle given as image fractions (operator torso,
  forearm strip, or any static occluder);
* ``BlankCamera`` and ``ZeroProprioception`` are the remaining two primitives.

Masks are computed from the observation's own ``qpos`` and applied identically
in training and deployment.  Optional training-time augmentation only ever
*dilates* the mask, never shrinks it, so it cannot reveal the operator.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .flash_aloha import FlashAlohaMasker, load_masking_config
from .geometry import Camera

LITEARM_JOINTS = tuple(f"joint{index}.pos" for index in range(1, 8))


# --------------------------------------------------------------------------- #
# Operations
# --------------------------------------------------------------------------- #
@dataclass
class ProjectPolygon:
    """A polygon in metres projected through FK + a camera.

    ``frame`` is ``"end_effector"`` or ``"base"``.  For simplicity (and to match
    Flash ALOHA) the polygon is anchored at the link origin but uses the base
    axes: only the FK translation is used, not the link rotation.
    """

    camera: str
    corners: np.ndarray
    frame: str = "end_effector"
    arm: str = "self"

    def __post_init__(self) -> None:
        self.corners = np.asarray(self.corners, dtype=np.float64).reshape(-1, 3)
        if self.corners.shape[0] < 3:
            raise ValueError("a polygon needs at least three corners")
        if self.frame not in ("base", "end_effector"):
            raise ValueError(f"unknown frame {self.frame!r}")
        if self.arm != "self":
            raise ValueError("this single-arm Masker supports arm='self' only")

    def world_corners(self, arm, qpos: np.ndarray) -> np.ndarray:
        if self.frame == "base":
            origin = arm.link_position(qpos, "base")
        else:
            origin = arm.link_position(qpos, "end_effector")
        return self.corners + origin.reshape(1, 3)


@dataclass
class FixedRegion:
    """A rectangle in image fractions: ``x`` and ``y`` are ``[start, stop]``."""

    camera: str
    x: tuple[float, float]
    y: tuple[float, float]

    def __post_init__(self) -> None:
        for name, value in (("x", self.x), ("y", self.y)):
            if len(value) != 2 or not (0.0 <= value[0] < value[1] <= 1.0):
                raise ValueError(f"{name} must be [start, stop] with 0 <= start < stop <= 1")


@dataclass
class BlankCamera:
    camera: str


@dataclass
class ZeroProprioception:
    pass


@dataclass
class MaskAugment:
    """Training-time mask augmentation; dilation-only by construction."""

    dilate_px: int = 3
    jitter_px: float = 1.5
    probability: float = 0.5

    def active(self, rng: np.random.Generator) -> bool:
        return bool(rng.random() < self.probability)


# --------------------------------------------------------------------------- #
# Masker
# --------------------------------------------------------------------------- #
class Masker:
    """Apply a list of mask operations to named camera images and qpos."""

    def __init__(self, operations: Sequence[Any], cameras: Mapping[str, Camera],
                 arm, augment: MaskAugment | None = None,
                 strategy_name: str = "custom"):
        self.operations = list(operations)
        self.cameras = dict(cameras)
        self.arm = arm
        self.augment = augment
        self.strategy_name = strategy_name
        for op in self.operations:
            camera = getattr(op, "camera", None)
            if camera is not None and camera not in self.cameras:
                raise KeyError(f"mask refers to unknown camera {camera!r}; "
                               f"known: {sorted(self.cameras)}")

    # -- geometry ---------------------------------------------------------- #
    def polygons(self, qpos: np.ndarray, camera_name: str,
                 size: tuple[int, int]) -> list[np.ndarray]:
        """Projected polygons for one camera at ``(width, height)``."""
        camera = self.cameras[camera_name].scaled(*size)
        width, height = size
        out: list[np.ndarray] = []
        for op in self.operations:
            if isinstance(op, ProjectPolygon) and op.camera == camera_name:
                corners = op.world_corners(self.arm, np.asarray(qpos, dtype=np.float64))
                out.append(camera.project_polygon(corners, pixel_limit=3000.0))
        return out

    def render_mask(self, qpos: np.ndarray, camera_name: str,
                    size: tuple[int, int], augment: bool = False,
                    rng: np.random.Generator | None = None) -> np.ndarray:
        """Binary uint8 mask (255 = masked) for one camera."""
        width, height = int(size[0]), int(size[1])
        mask = np.zeros((height, width), dtype=np.uint8)
        rng = rng or np.random.default_rng(0)
        do_aug = bool(augment and self.augment is not None and self.augment.active(rng))
        camera = self.cameras[camera_name].scaled(width, height)
        for op in self.operations:
            if isinstance(op, ProjectPolygon) and op.camera == camera_name:
                corners = op.world_corners(self.arm, np.asarray(qpos, dtype=np.float64))
                polygon = camera.project_polygon(corners, pixel_limit=3000.0)
                if do_aug and self.augment is not None and self.augment.jitter_px > 0:
                    noise = rng.normal(0.0, self.augment.jitter_px, size=polygon.shape)
                    polygon = np.round(polygon + noise).astype(np.int32)
                cv2.fillPoly(mask, [polygon.reshape(-1, 1, 2)], 255)
            elif isinstance(op, FixedRegion) and op.camera == camera_name:
                x0, x1 = (int(round(v * width)) for v in op.x)
                y0, y1 = (int(round(v * height)) for v in op.y)
                mask[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = 255
            elif isinstance(op, BlankCamera) and op.camera == camera_name:
                mask[:] = 255
        if do_aug and self.augment is not None and self.augment.dilate_px > 0:
            k = 2 * int(self.augment.dilate_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.dilate(mask, kernel)
        return mask

    def masks_only(self) -> bool:
        return all(isinstance(op, (BlankCamera, ZeroProprioception)) for op in self.operations)

    @property
    def zero_proprioception(self) -> bool:
        return any(isinstance(op, ZeroProprioception) for op in self.operations)

    # -- application ------------------------------------------------------- #
    def apply(self, images: Mapping[str, np.ndarray], qpos: np.ndarray,
              augment: bool = False,
              rng: np.random.Generator | None = None) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Return masked copies of ``images`` and ``qpos``.

        Images are ``{camera_name: HWC uint8}``.  Cameras not mentioned by any
        operation are returned unchanged (but still copied when masked).
        """
        rng = rng or np.random.default_rng(0)
        out: dict[str, np.ndarray] = {}
        for name, image in images.items():
            image = np.asarray(image)
            if name not in self.cameras:
                out[name] = image.copy()
                continue
            size = (image.shape[1], image.shape[0])
            mask = self.render_mask(qpos, name, size, augment=augment, rng=rng)
            if mask.any():
                image = image.copy()
                image[mask > 0] = 0
            out[name] = image
        qpos_out = np.asarray(qpos).copy()
        if self.zero_proprioception:
            qpos_out = np.zeros_like(qpos_out)
        return out, qpos_out

    # -- contract ---------------------------------------------------------- #
    def contract(self) -> dict:
        """Stable digest of operations + calibration; a checkpoint can pin it."""
        def camera_dict(camera: Camera) -> dict:
            return {
                "width": camera.width,
                "height": camera.height,
                "K": np.round(camera.K, 8).tolist(),
                "T_world_camera": np.round(camera.T_world_camera, 8).tolist(),
            }

        payload = {
            "strategy": self.strategy_name,
            "cameras": {name: camera_dict(cam) for name, cam in sorted(self.cameras.items())},
            "operations": [],
            "arm": {
                "type": type(self.arm).__name__,
                "base": np.round(getattr(self.arm, "base", np.zeros(2)), 8).tolist(),
                "link1": getattr(self.arm, "link1", None),
                "link2": getattr(self.arm, "link2", None),
                "urdf_sha256": (
                    hashlib.sha256(Path(self.arm.urdf_path).read_bytes()).hexdigest()
                    if getattr(self.arm, "urdf_path", None) else None
                ),
            },
        }
        for op in self.operations:
            if isinstance(op, ProjectPolygon):
                payload["operations"].append({
                    "type": "project", "camera": op.camera, "frame": op.frame,
                    "arm": op.arm,
                    "corners": np.round(op.corners, 8).tolist(),
                })
            elif isinstance(op, FixedRegion):
                payload["operations"].append({
                    "type": "region", "camera": op.camera,
                    "x": list(op.x), "y": list(op.y),
                })
            elif isinstance(op, BlankCamera):
                payload["operations"].append({"type": "blank", "camera": op.camera})
            elif isinstance(op, ZeroProprioception):
                payload["operations"].append({"type": "zero", "target": "proprioception"})
            else:  # pragma: no cover - defensive
                raise TypeError(f"unknown mask operation {op!r}")
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return {"strategy": self.strategy_name, "sha256": digest}


class FlashTransform:
    """Share one named-state to RGB transform between data export and deployment."""

    def __init__(self, config: Path, strategy: str, sizes: dict, state_names: list[str],
                 joint_unit: str | None):
        document = load_masking_config(config)
        if strategy not in document["strategies"]:
            raise ValueError(f"strategy {strategy!r} is missing from {config}")
        operations = document["strategies"][strategy]
        setup = document.get("calibration")
        aliases = {}
        if setup is not None:
            aliases = {
                "overhead": setup["overhead_camera"]["name"],
                "wrist": next(iter(setup["arms"].values()))["wrist_camera"],
            }
        self.sizes = {}
        projected = any("project" in operation for operation in operations)
        for operation in operations:
            kind, spec = next(iter(operation.items()))
            if kind in ("zero", "blank"):
                raise ValueError(f"{kind} is an ablation; use a strategy with region/project operations")
            if kind == "project" and spec["arm"] == "other":
                continue
            camera = aliases.get(spec["camera"], spec["camera"])
            if camera not in sizes:
                raise ValueError(f"strategy camera {camera!r} is missing from the dataset")
            if kind == "project" and sizes[camera] != tuple(setup["image_size"]):
                raise ValueError(f"{camera}: projection requires the calibrated image size {setup['image_size']}")
            self.sizes[camera] = sizes[camera]
        if not self.sizes:
            raise ValueError("the strategy has no active mask operation for this single arm")
        self.joint_unit = joint_unit if projected else None
        self.joint_indices = ()
        self.state_names = tuple(state_names) if projected else ()
        if projected:
            if joint_unit not in ("rad", "deg") or setup.get("joints_per_arm", 7) != 7:
                raise ValueError("for projection provide --joint-unit rad|deg and a seven-joint model")
            if any(self.state_names.count(name) != 1 for name in LITEARM_JOINTS):
                raise ValueError(f"observation.state must name each of {LITEARM_JOINTS} once")
            self.joint_indices = tuple(self.state_names.index(name) for name in LITEARM_JOINTS)
        self.masker = FlashAlohaMasker(strategy, config, calibrate=projected)
        if projected and self.masker.arm.joints_per_arm != len(LITEARM_JOINTS):
            raise ValueError("the configured MJCF does not match the LiteArm joint count")

    def contract(self) -> dict:
        return {
            "masker": self.masker.contract(), "camera_sizes": {k: list(v) for k, v in self.sizes.items()},
            "joint_unit": self.joint_unit, "state_names": list(self.state_names),
            "fk_joint_names": list(LITEARM_JOINTS) if self.joint_indices else [],
        }

    def __call__(self, images: dict[str, np.ndarray], state) -> dict[str, np.ndarray]:
        selected = {camera: images[camera] for camera in self.sizes}
        for camera, (width, height) in self.sizes.items():
            if selected[camera].dtype != np.uint8 or selected[camera].shape != (height, width, 3):
                raise ValueError(f"{camera}: expected {width}x{height} uint8 RGB")
        joints = np.empty(0)
        if self.joint_indices:
            state = np.asarray(state, dtype=np.float64)
            if state.shape != (len(self.state_names),):
                raise ValueError("state shape disagrees with the named observation.state schema")
            joints = state[list(self.joint_indices)]
            if not np.isfinite(joints).all():
                raise ValueError("projection requires finite joint positions")
            if self.joint_unit == "deg":
                joints = np.deg2rad(joints)
        masked, _ = self.masker.mask(selected, joints)
        return {**images, **masked}
