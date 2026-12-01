"""Connect to the supported LiteArm and LiteGrip without exporting driver APIs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import CHANNELS, JOINTS, Limits, Profile
from .cameras import camera_configs, read_cameras


@contextmanager
def device_lock(profile: Profile):
    # Prevent two invocations of this project for the same arm or CAN motor.
    keys = (f"arm:{Path(profile.arm_port).resolve()}", f"can:{profile.can_channel}:{profile.can_id}")
    directory = Path(tempfile.gettempdir()) / f"litearm-flash-aloha-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    with ExitStack() as stack:
        for key in sorted(keys):
            path = directory / hashlib.sha256(key.encode()).hexdigest()
            lock = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("a local LiteArm workflow already owns this device") from exc
        yield


def check_calibration(profile: Profile) -> tuple[float, float, str]:
    calibration_hash = profile.calibration_hash()
    data = json.loads(profile.gripper_calibration.read_text(encoding="utf-8"))
    for key, expected in (("channel", profile.can_channel), ("can_id", profile.can_id),
                          ("mst_id", profile.can_feedback_id)):
        if data.get(key) is not None and data[key] != expected:
            raise ValueError(f"LiteGrip calibration {key} differs from the device profile")
    closed, opened, scale = (float(data[key]) for key in ("zero_position_rad", "max_position_rad", "rad_to_mm"))
    if data.get("calibrated", True) is not True or not all(map(math.isfinite, (closed, opened, scale))):
        raise ValueError("LiteGrip calibration is invalid")
    travel_rad = abs(opened - closed)
    if travel_rad <= 0 or scale <= 0 or not math.isfinite(travel_rad * scale):
        raise ValueError("LiteGrip calibration has no valid usable travel")
    return travel_rad, scale, calibration_hash


def _arm_feedback(arm, profile: Profile, *, enabled: bool, queried: bool = False):
    msg = arm.get_status_now(timeout=0.5) if queried else arm.get_state(timeout=0.02)
    state = msg.value
    if state is None or state.n != len(JOINTS):
        raise RuntimeError("missing seven-joint LiteArm feedback")
    if state.faulted or state.flag_names or state.cart_busy or state.mode_name == "ZERO_G":
        raise RuntimeError(f"unsafe LiteArm status: {state.mode_name} {state.flag_names}, axes={state.joint_fault}")
    if state.enabled != enabled:
        raise RuntimeError("LiteArm drive state differs from the requested session")
    profile.timing.check(time.monotonic(), (msg.timestamp,), ())
    q = np.asarray(state.q, dtype=np.float64)
    if not np.isfinite(q).all():
        raise RuntimeError("non-finite joint feedback")
    if (limits := profile.motion) is not None:
        limits.check_joints(q)
        temp = np.asarray([(joint.t_mos, joint.t_coil) for joint in state.joints])
        torque = np.asarray(state.tau)
        if not np.isfinite(torque).all() or np.any(np.abs(torque) > limits.joint_torque_nm):
            raise RuntimeError("LiteArm torque feedback exceeds the configured stop threshold")
        if not np.isfinite(temp).all() or np.any(temp > limits.max_arm_temp_c):
            raise RuntimeError("LiteArm temperature feedback exceeds the configured stop threshold")
    return q, msg.timestamp


def _check_firmware_limits(limits: Limits | None, bounds) -> None:
    if limits is not None and (bounds.n != len(JOINTS) or any(
        safe_min > low or safe_max < high for safe_min, low, high, safe_max in
        zip(bounds.lo, limits.joint_min_rad, limits.joint_max_rad, bounds.hi, strict=True)
    )):
        raise ValueError("local joint workspace must fit inside the firmware soft limits with margin")


def _probe(profile: Profile, *, approved_calibration: str | None = None) -> dict:
    from lerobot.cameras.utils import make_cameras_from_configs
    from litearm import Arm
    from litearm_lerobot.safety import read_safe_limits
    from litegrip import LiteGrip

    travel_rad, scale, calibration_hash = check_calibration(profile)
    if approved_calibration is not None and approved_calibration != calibration_hash:
        raise ValueError("LiteGrip calibration changed after policy preflight")
    limits = profile.motion
    if limits is not None and not 0 < limits.gripper_open_mm <= travel_rad * scale:
        raise ValueError("gripper_open_mm must fit inside the calibrated stroke")
    with ExitStack() as stack:
        cameras = make_cameras_from_configs(camera_configs(profile))
        for camera in cameras.values():
            camera.connect()
            stack.callback(camera.disconnect)
        arm = Arm(port=profile.arm_port)
        stack.callback(arm.close)
        arm.connect()
        bounds = read_safe_limits(arm)
        _check_firmware_limits(limits, bounds)
        grip = LiteGrip(channel=profile.can_channel, can_id=profile.can_id,
                        mst_id=profile.can_feedback_id, disable_on_disconnect=False)
        stack.callback(grip.disconnect)
        grip.connect()
        if not grip.load_calibration(path=str(profile.gripper_calibration)) or not grip.config.calibrated:
            raise RuntimeError("the selected LiteGrip calibration could not be loaded")
        if not grip.refresh_status():
            raise RuntimeError("the read-only LiteGrip status request could not be sent")
        feedback = grip.get_state(wait=True)
        grip_stamp = time.monotonic() - (feedback.data_age_s if feedback.data_age_s is not None else math.inf)
        if not feedback.fresh or feedback.error_code != 0 or not math.isfinite(feedback.position_mm):
            raise RuntimeError(f"need fresh, disabled LiteGrip feedback (status {feedback.error_code})")
        q, arm_stamp = _arm_feedback(arm, profile, enabled=False, queried=True)
        _, cameras_at = read_cameras(cameras)
        profile.timing.check(time.monotonic(), (arm_stamp, grip_stamp), tuple(cameras_at.values()))
        return {"arm_firmware": arm.firmware, "joint_rad": q.tolist(), "gripper_mm": feedback.position_mm,
                "joint_limits_rad": [list(bounds.lo), list(bounds.hi)], "gripper_travel_rad": travel_rad,
                "gripper_calibration_sha256": calibration_hash,
                "host_sample_skew_s": max(arm_stamp, grip_stamp, *cameras_at.values()) -
                                      min(arm_stamp, grip_stamp, *cameras_at.values())}


def probe(profile: Profile) -> dict:
    profile.require_devices()
    with device_lock(profile):
        return {"mode": "read_only", **_probe(profile)}


@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    images: dict[str, np.ndarray]
    state_times: tuple[float, ...]
    image_times: dict[str, float]

    @property
    def oldest_time(self) -> float:
        return min(*self.state_times, *self.image_times.values())


class Device:
    """Adapt feedback and accepted targets from the pinned company Robot adapter."""

    def __init__(self, robot, profile: Profile, arm_only_sender: Callable) -> None:
        self.robot = robot
        self.profile = profile
        self._send_arm_only = arm_only_sender
        self.travel_rad = robot._gripper.travel_rad

    def feedback(self) -> tuple[np.ndarray, tuple[float, ...]]:
        self.robot._raise_if_servo_died()
        q, arm_stamp = _arm_feedback(self.robot._arm, self.profile, enabled=True)
        grip = self.robot._gripper
        grip._raise_if_failed()
        state = grip._gripper.get_state(wait=False)
        grip._validate_state(state)
        grip_stamp = time.monotonic() - state.data_age_s
        stamps = (arm_stamp, grip_stamp)
        self.profile.timing.check(time.monotonic(), stamps, ())
        opening = float(state.position_mm) / float(grip._gripper.config.rad_to_mm)
        return np.r_[q, opening], stamps

    def observe(self) -> Observation:
        q, stamps = self.feedback()
        images, cameras_at = read_cameras(self.robot.cameras)
        self.profile.timing.check(time.monotonic(), stamps, tuple(cameras_at.values()))
        return Observation(q, images, stamps, cameras_at)

    def send(self, target: np.ndarray) -> np.ndarray:
        if len(target) == len(JOINTS):
            return np.asarray(self._send_arm_only(self.robot, {"action": target.tolist()})["action"])
        accepted = self.robot.send_action(dict(zip(CHANNELS, target.tolist(), strict=True)))
        return np.asarray([accepted[name] for name in CHANNELS])


@contextmanager
def active_device(profile: Profile, cancelled: Callable[[], bool], *, approved_calibration: str | None = None):
    from litearm_lerobot.config import LiteArmRobotConfig
    from litearm_lerobot.grip_camera_robot import LiteArmGripCameraRobot, LiteArmGripCameraRobotConfig
    from litearm_lerobot.gripper import LiteGripOptions
    from litearm_lerobot.robot import LiteArmRobot

    limits = profile.require_motion()
    options = LiteGripOptions(enabled=True, channel=profile.can_channel, can_id=profile.can_id,
                              calibration_file=str(profile.gripper_calibration), open_position_mm=limits.gripper_open_mm,
                              speed_mm_s=limits.gripper_speed_mm_s, grasp_force_n=limits.gripper_force_n,
                              max_temperature_c=limits.max_gripper_temp_c, feedback_timeout_s=profile.timing.state_max_age_s)
    config = LiteArmGripCameraRobotConfig(
        port=profile.arm_port, cameras=camera_configs(profile), enable_on_connect=True,
        speed_limit=list(limits.joint_speed_rad_s), accel_limit=list(limits.joint_accel_rad_s2),
        limit_margin=LiteArmRobotConfig.limit_margin, disable_on_disconnect=False, gripper=options,
    )
    config.validate()
    with device_lock(profile):
        checked = _probe(profile, approved_calibration=approved_calibration)
        if checked["gripper_calibration_sha256"] != profile.calibration_hash():
            raise RuntimeError("LiteGrip calibration changed after the read-only probe")
        robot = LiteArmGripCameraRobot(config)
        if cancelled():
            raise RuntimeError("hardware startup was cancelled before enabling")
        try:
            robot.connect()
            _check_firmware_limits(limits, robot._limits)
            device = Device(robot, profile, LiteArmRobot.send_action)
            if not math.isclose(checked["gripper_travel_rad"], device.travel_rad):
                raise RuntimeError("active gripper range differs from the verified calibration")
            yield device
        finally:
            robot.disconnect()
