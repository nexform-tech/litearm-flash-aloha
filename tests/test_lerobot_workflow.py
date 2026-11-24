"""Check named joints and native LeRobot v3 round-tripping."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pytest

from occlusion_masking import flash_aloha
from occlusion_masking.lerobot_workflow import (
    AUDIT_PATH, LEROBOT_VERSION, LITEARM_JOINTS, FlashTransform, open_dataset,
)
from test_flash_aloha import make_config

ROOT = Path(__file__).resolve().parents[1]
WRIST = "observation.images.wrist"
SIDE = "observation.images.side"
STATE = "observation.state"
NAMES = [*LITEARM_JOINTS, "gripper.pos"]


def test_flash_indexes_named_joints_and_converts_units(tmp_path, monkeypatch):
    config, arm = make_config(tmp_path)
    monkeypatch.setattr(flash_aloha, "MujocoArm", lambda *args, **kwargs: arm)
    state_names = NAMES[::-1]
    state = np.array([1234, 70, 60, 50, 40, 30, 20, 10], dtype=np.float32)
    sizes = {"overhead": (100, 100), "wrist": (100, 100)}
    images = {key: np.full((100, 100, 3), 255, dtype=np.uint8) for key in sizes}
    transform = FlashTransform(config, "end_effector", sizes, state_names, "deg")
    original_mask = transform.masker.mask

    def check_joints(rgb, joints):
        np.testing.assert_allclose(joints, np.deg2rad([10, 20, 30, 40, 50, 60, 70]))
        return original_mask(rgb, joints)

    monkeypatch.setattr(transform.masker, "mask", check_joints)
    result = transform(images, state)
    assert (result["overhead"] == 0).any()
    assert np.all(images["overhead"] == 255) and state[0] == 1234
    with pytest.raises(ValueError, match="calibrated image size"):
        FlashTransform(config, "end_effector", {**sizes, "overhead": (200, 200)}, state_names, "deg")
    with pytest.raises(ValueError, match="no active mask"):
        FlashTransform(config, "other_arm", sizes, state_names, "deg")
    with pytest.raises(ValueError, match="ablation"):
        FlashTransform(config, "zero_proprio", sizes, state_names, "deg")


@pytest.fixture
def native_source(tmp_path, monkeypatch):
    try:
        installed = metadata.version("lerobot")
    except metadata.PackageNotFoundError:
        installed = None
    if installed != LEROBOT_VERSION:
        pytest.skip(f"native dataset test needs lerobot=={LEROBOT_VERSION}")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    path = tmp_path / "source"
    video = {"dtype": "video", "shape": (64, 96, 3), "names": ["height", "width", "channels"]}
    joints = {"dtype": "float32", "shape": (8,), "names": NAMES}
    source = LeRobotDataset.create(
        "local/source", 30, {WRIST: video, SIDE: video, STATE: joints, "action": joints},
        root=path, robot_type="test_kinesthetic", vcodec="h264", encoder_threads=2,
    )
    for episode, length in enumerate((4, 5)):
        for index in range(length):
            color = 66 + episode * 45 + index * 9
            image = np.full((64, 96, 3), color, dtype=np.uint8)
            image[36:56, 54:76] = [20, 220, 200]
            image[3:16, 4:30] = [205, 82, 100] if index != 1 else color
            state = np.arange(8, dtype=np.float32) + episode * 10 + index * 0.125
            source.add_frame({STATE: state, "action": state + 0.5, WRIST: image, SIDE: 255 - image,
                              "task": f"fixture task {1 - episode}"})
        source.save_episode(parallel_encoding=False)
    source.finalize()
    return path


def cli(*args, error=None):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/prepare_lerobot.py"), *map(str, args)],
        capture_output=True, text=True,
    )
    if error is not None:
        assert result.returncode != 0 and error in result.stderr, result.stderr
        return
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def file_hashes(root):
    return {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def test_native_flash_export_preserves_episode_and_control_features(tmp_path, native_source):
    original = open_dataset(native_source, "pyav")
    assert original.meta.get_video_file_path(0, WRIST) == original.meta.get_video_file_path(1, WRIST)
    assert original.meta.episodes[1][f"videos/{WRIST}/from_timestamp"] > 0
    hashes = file_hashes(native_source)
    request = ("--root", native_source)
    assert cli("inspect", *request)["total_frames"] == 9

    config = tmp_path / "flash.yaml"
    config.write_text(f"strategies:\n  edge:\n    - region: {{camera: {WRIST}, x: [0, 0.4], y: [0, 0.33]}}\n")
    flash_args = ("flash", *request, "--config", config, "--strategy", "edge", "--video-backend", "pyav")
    cli(*flash_args, "--output", native_source / "child", error="separate from the source")
    preview_root = tmp_path / "preview"
    cli(*flash_args, "--preview-episode", 1, "--output", preview_root)
    preview = cv2.imread(str(preview_root / WRIST / "00000000.png"))
    assert preview.shape == (64, 192, 3)
    assert preview[6, 6].any() and not preview[6, 102].any()

    output = tmp_path / "flash"
    audit = cli(*flash_args, "--output", output)
    assert audit["rgb_changed_frames_before_encoding"] == {WRIST: 9, SIDE: 0}
    assert json.loads((output / AUDIT_PATH).read_text()) == audit
    cli(*flash_args, "--output", output, error="fresh output directory")

    exported = open_dataset(output, "pyav")
    assert (exported.fps, len(exported), exported.meta.total_episodes) == (30, 9, 2)
    assert exported.meta.info["splits"] == original.meta.info["splits"]
    assert exported.features[STATE]["names"] == NAMES
    assert exported.features["action"]["names"] == NAMES
    for index in range(len(exported)):
        before, after = original[index], exported[index]
        assert before["task"] == after["task"]
        for key in (STATE, "action", "index", "episode_index", "frame_index", "timestamp"):
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)
    assert exported[4][WRIST].numpy()[:, 5:14, 5:28].mean() < 0.03
    assert file_hashes(native_source) == hashes
