import json
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
import pytest

from shared._paths import ROOT
from real_robot.config import CHANNELS, GRIPPER_MODE, Limits, Profile, Timing, dataset_contract
from real_robot.control.device import Observation
from real_robot.control.motion import MotionSession, checked_target
from real_robot.inference.preflight import verify_checkpoint


def limits():
    return Limits.load({
        "joint_min_rad": [-0.5] * 7, "joint_max_rad": [0.5] * 7,
        "joint_speed_rad_s": [0.1] * 7, "joint_accel_rad_s2": [0.2] * 7, "joint_torque_nm": [1.0] * 7,
        "max_target_delta_rad": 0.04, "max_arm_temp_c": 40, "gripper_open_mm": 12,
        "gripper_speed_mm_s": 3, "gripper_force_n": 3, "max_gripper_temp_c": 40,
        "command_timeout_s": 0.18, "gripper_mode": GRIPPER_MODE,
    })


def test_config_is_offline_and_timestamps_require_fresh_synchronized_samples():
    profile = Profile.load(ROOT / "configs/real_robot.example.json")
    assert profile.motion is None
    with pytest.raises(ValueError, match="camera"):
        profile.require_devices()
    timing = Timing(0.2, 0.2, 0.04)
    timing.check(1.0, (0.97, 0.98), (0.96, 0.99))
    with pytest.raises(RuntimeError, match="stale"):
        timing.check(1.0, (0.79,), (0.95,))
    with pytest.raises(RuntimeError, match="skew"):
        timing.check(1.0, (0.90,), (0.99,))


@pytest.mark.parametrize(("action", "reason"), [
    ([0] * 6, "finite"), ([0] * 7 + [float("nan")], "finite"),
    ([1] + [0] * 7, "workspace"), ([0.1] + [0] * 7, "jumps"),
    ([0] * 7 + [3], "gripper"),
])
def test_target_is_rejected_before_writing(action, reason):
    with pytest.raises(ValueError, match=reason):
        checked_target(action, np.zeros(8), None, limits(), 1.2)


class FakeDevice:
    def __init__(self):
        self.closed = Event()
        self.commands = []
        self.travel_rad = 1.2

    @contextmanager
    def open(self, cancelled):
        assert not cancelled()
        try:
            yield self
        finally:
            self.closed.set()

    def observe(self):
        now = monotonic()
        return Observation(np.zeros(8), {}, (now, now), {})

    def send(self, target):
        self.commands.append(target.copy())
        return target.copy()


def test_watchdog_stops_while_the_policy_has_no_next_command():
    device = FakeDevice()
    with pytest.raises(RuntimeError, match="watchdog expired"):
        with MotionSession(device.open, limits(), max_seconds=3) as session:
            target = np.r_[np.zeros(7), 0.5]
            accepted, measured = session.send(target, observation_time=session.observe().oldest_time)
            assert np.array_equal(accepted, target)
            assert np.all(measured.state == 0)
            assert device.closed.wait(timeout=2)
            session.observe()
    assert len(device.commands) == 1


def test_expired_prediction_and_interrupt_close_without_a_motion_write():
    device = FakeDevice()
    with pytest.raises(TimeoutError, match="source observation has expired"):
        with MotionSession(device.open, limits(), max_seconds=3) as session:
            session.send(np.zeros(8), observation_time=session.observe().oldest_time - 2)
    assert device.closed.is_set() and not device.commands
    device = FakeDevice()
    with pytest.raises(KeyboardInterrupt):
        with MotionSession(device.open, limits(), max_seconds=3):
            raise KeyboardInterrupt
    assert device.closed.is_set() and not device.commands


def test_stale_device_feedback_stops_without_writing_a_target():
    device = FakeDevice()
    first_observation = device.observe
    disconnected = Event()

    def observe_until_disconnect():
        if disconnected.is_set():
            raise RuntimeError("stale robot feedback")
        return first_observation()

    device.observe = observe_until_disconnect
    with pytest.raises(RuntimeError, match="stale robot feedback"):
        with MotionSession(device.open, limits(), max_seconds=3) as session:
            disconnected.set()
            assert device.closed.wait(timeout=2)
            session.send(np.zeros(8), observation_time=monotonic())
    assert not device.commands


def data_and_checkpoint(tmp_path: Path):
    profile = Profile.load(ROOT / "configs/real_robot.example.json")
    vectors = {"dtype": "float32", "shape": [8], "names": list(CHANNELS)}
    camera = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]}
    root = tmp_path / "source"
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": 30, "robot_type": "litearm_grip_camera",
        "features": {"action": vectors, "observation.state": vectors,
                     "observation.images.front": camera, "observation.images.wrist": camera},
    }))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "train_config.json").write_text(json.dumps({"dataset": {"root": str(root)}}))
    (checkpoint / "config.json").write_text(json.dumps({
        "type": "act",
        "input_features": {"observation.state": {"shape": [8]},
                           "observation.images.front": {"shape": [3, 480, 640]},
                           "observation.images.wrist": {"shape": [3, 480, 640]}},
        "output_features": {"action": {"shape": [8]}},
    }))
    manifest = {**dataset_contract(profile.task), "source_backend": "synthetic", "action_source": "test"}
    return profile, checkpoint, meta / "real_robot_collection.json", manifest


def test_checkpoint_with_meter_slide_or_synthetic_data_cannot_enter_motion(tmp_path):
    profile, checkpoint, path, manifest = data_and_checkpoint(tmp_path)
    path.write_text(json.dumps({**manifest, "action_units": ["rad"] * 7 + ["m"]}))
    with pytest.raises(ValueError, match="action_units"):
        verify_checkpoint(checkpoint, profile)
    path.write_text(json.dumps(manifest))
    verified = verify_checkpoint(checkpoint, profile)
    assert verified.mask is None
    with pytest.raises(ValueError, match="real-robot training data"):
        verify_checkpoint(checkpoint, profile, require_live=True)


def test_raw_checkpoint_rejects_unexpected_mask_options(tmp_path):
    profile, checkpoint, path, manifest = data_and_checkpoint(tmp_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mask options"):
        verify_checkpoint(checkpoint, profile, mask_config=ROOT / "configs/flash_region_example.yaml",
                          mask_strategy="overhead_left_edge")
