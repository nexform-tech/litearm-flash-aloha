"""Hardware profile and observation contract for the single-arm workflows."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAMERAS = ("front", "wrist")
IMAGE_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
WIDTH, HEIGHT, FPS = 640, 480, 30
JOINTS = tuple(f"joint{index}.pos" for index in range(1, 8))
CHANNELS = (*JOINTS, "gripper.pos")
UNITS = ("rad",) * len(CHANNELS)
GRIPPER_MODE = "calibrated_opening_rad_to_open_grasp"


def file_hash(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _joint_vector(values, name: str, *, positive_only: bool = False) -> tuple[float, ...]:
    if not isinstance(values, list) or len(values) != len(JOINTS):
        raise ValueError(f"{name} must have seven entries in joint1..joint7 order")
    if positive_only:
        return tuple(positive(value, name) for value in values)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in values):
        raise ValueError(f"{name} must contain only finite joint positions")
    return tuple(map(float, values))


@dataclass(frozen=True)
class Timing:
    state_max_age_s: float
    camera_max_age_s: float
    max_skew_s: float

    def check(self, now: float, state_times: tuple[float, ...], camera_times: tuple[float, ...]) -> None:
        for samples, limit, source in ((state_times, self.state_max_age_s, "robot state"),
                                       (camera_times, self.camera_max_age_s, "camera")):
            if any(not math.isfinite(stamp) or not 0 <= now - stamp <= limit for stamp in samples):
                raise RuntimeError(f"missing, stale, or invalid {source} timestamp")
        stamps = (*state_times, *camera_times)
        if max(stamps) - min(stamps) > self.max_skew_s:
            raise RuntimeError("camera and robot samples exceed the configured time skew")


@dataclass(frozen=True)
class Limits:
    joint_min_rad: tuple[float, ...]
    joint_max_rad: tuple[float, ...]
    joint_speed_rad_s: tuple[float, ...]
    joint_accel_rad_s2: tuple[float, ...]
    joint_torque_nm: tuple[float, ...]
    max_target_delta_rad: float
    max_arm_temp_c: float
    gripper_open_mm: float
    gripper_speed_mm_s: float
    gripper_force_n: float
    max_gripper_temp_c: float
    command_timeout_s: float
    gripper_mode: str

    @classmethod
    def load(cls, raw: dict) -> Limits:
        if not isinstance(raw, dict) or set(raw) != set(cls.__dataclass_fields__):
            raise ValueError(f"motion requires exactly {', '.join(cls.__dataclass_fields__)}")
        bounds = tuple(_joint_vector(raw[name], name) for name in ("joint_min_rad", "joint_max_rad"))
        if any(low >= high for low, high in zip(*bounds, strict=True)):
            raise ValueError("each joint_min_rad must be lower than joint_max_rad")
        vectors = tuple(_joint_vector(raw[name], name, positive_only=True)
                        for name in ("joint_speed_rad_s", "joint_accel_rad_s2", "joint_torque_nm"))
        scalars = {name: positive(raw[name], name) for name in tuple(cls.__dataclass_fields__)[5:-1]}
        if scalars["command_timeout_s"] < 1 / FPS:
            raise ValueError("command_timeout_s must cover at least one control tick")
        if raw["gripper_mode"] != GRIPPER_MODE:
            raise ValueError(f"confirm the controller's gripper_mode is {GRIPPER_MODE}")
        return cls(*bounds, *vectors, **scalars, gripper_mode=GRIPPER_MODE)

    def check_joints(self, positions) -> None:
        if np.any(positions < self.joint_min_rad) or np.any(positions > self.joint_max_rad):
            raise ValueError("joint position outside the approved workspace limits")


@dataclass(frozen=True)
class Profile:
    task: str
    timing: Timing
    cameras: dict[str, str | None]
    arm_port: str | None
    can_channel: str | None
    can_id: int | None
    can_feedback_id: int | None
    gripper_calibration: Path | None
    motion: Limits | None

    @classmethod
    def load(cls, path: Path) -> Profile:
        raw = json.loads(path.read_text(encoding="utf-8"))
        task = raw["task"]
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must contain the training instruction")
        cameras = raw["cameras"]
        if set(cameras) != set(CAMERAS):
            raise ValueError("specify the front and wrist camera device paths")
        devices = [cameras[name] for name in CAMERAS] + [raw["arm_port"]]
        if any(path is not None and (not isinstance(path, str) or not path.startswith("/dev/"))
               for path in devices):
            raise ValueError("camera and arm paths must be explicit /dev/ paths")
        if all(cameras.values()) and Path(cameras["front"]).resolve() == Path(cameras["wrist"]).resolve():
            raise ValueError("front and wrist must identify different cameras")
        timing = Timing(**{key: positive(raw["timing"][key], key) for key in Timing.__dataclass_fields__})
        grip = raw["gripper"]
        channel = grip["channel"]
        if channel is not None and (not isinstance(channel, str) or not channel.strip()):
            raise ValueError("gripper.channel must name the SocketCAN interface")
        for key in ("can_id", "feedback_id"):
            value = grip[key]
            if value is not None and (type(value) is not int or not 0 <= value <= 0x7FF):
                raise ValueError(f"gripper.{key} must be an 11-bit CAN identifier")
        if grip["can_id"] is not None and grip["can_id"] == grip["feedback_id"]:
            raise ValueError("gripper command and feedback IDs must differ")
        calibration = (path.parent / Path(grip["calibration_file"]).expanduser()).resolve() if grip["calibration_file"] else None
        motion = Limits.load(raw["motion"]) if raw["motion"] is not None else None
        return cls(task.strip(), timing, dict(cameras), raw["arm_port"], channel, grip["can_id"],
                   grip["feedback_id"], calibration, motion)

    def require_cameras(self) -> None:
        if not all(self.cameras.values()):
            raise ValueError("configure both physical camera paths in a local profile")

    def calibration_hash(self) -> str:
        if self.gripper_calibration is None or not self.gripper_calibration.is_file():
            raise ValueError("configure an existing LiteGrip calibration_file in the local profile")
        return file_hash(self.gripper_calibration)

    def require_devices(self) -> None:
        self.require_cameras()
        self.calibration_hash()
        if any(value is None for value in (self.arm_port, self.can_channel, self.can_id, self.can_feedback_id)):
            raise ValueError("configure arm_port, CAN interface, command ID, and feedback ID")

    def require_motion(self) -> Limits:
        self.require_devices()
        if self.motion is None:
            raise ValueError("configure and verify the local motion limits before enabling")
        return self.motion


def dataset_contract(task: str) -> dict:
    return {
        "state_units": list(UNITS), "action_units": list(UNITS),
        "schema_version": 1, "task": task, "fps": FPS, "image_size_wh": [WIDTH, HEIGHT],
        "camera_keys": list(IMAGE_KEYS), "state_names": list(CHANNELS), "action_names": list(CHANNELS),
        "action_encoding": "absolute_joint_targets_and_calibrated_gripper_opening",
    }
