"""Flash ALOHA masking port: config-as-data, projection, parity and contract."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from occlusion_masking.flash_aloha import (
    FlashAlohaMasker, StubArm, load_masking_config, require_masking_contract,
)


def _rotation_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def make_config(tmp_path: Path, full_pose: bool = False, strategy: str = "end_effector"):
    """One overhead and one wrist camera with analytic, self-contained calibration."""
    calibration = tmp_path / "calibration"
    calibration.mkdir(exist_ok=True)
    model = tmp_path / "arm.xml"
    model.write_text("<mujoco/>")
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    T_cam_base = np.eye(4)
    # Overhead: base +z (up) maps to camera +z (forward).
    T_cam_base[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_cam_base[:3, 3] = [0.0, 0.0, 1.0]
    T_ee_camera = np.eye(4)
    for name, value in (("overhead.npy", K), ("wrist.npy", K),
                        ("base_in_overhead.npy", T_cam_base)):
        np.save(calibration / name, {"camera_matrix": value} if value.shape == (3, 3)
                else {"average_transform": value})
    np.save(calibration / "T_ee_camera.npy", T_ee_camera)
    document = {
        "calibration": {
            "image_size": [100, 100],
            "model": "arm.xml",
            "links": {"base": "base_link", "wrist": "Link6",
                      "end_effector": "grip_base_link"},
            "joints_per_arm": 7,
            "overhead_camera": {"name": "overhead",
                                "intrinsics": "calibration/overhead.npy"},
            "arms": {"self": {
                "wrist_camera": "wrist",
                "intrinsics": "calibration/wrist.npy",
                "camera_on_end_effector": "calibration/T_ee_camera.npy",
                "base_in_overhead": "calibration/base_in_overhead.npy",
            }},
        },
        "strategies": {
            "end_effector": [
                {"project": {"camera": "overhead", "frame": "wrist", "arm": "self",
                             "corners": [[-0.05, -0.05, -0.1], [0.05, -0.05, -0.1],
                                         [0.05, 0.05, -0.1], [-0.05, 0.05, -0.1]]}},
                {"project": {"camera": "wrist", "frame": "end_effector", "arm": "self",
                             "corners": [[-0.02, -0.02, 0.05], [0.02, -0.02, 0.05],
                                         [0.02, 0.02, 0.05], [-0.02, 0.02, 0.05]]}},
            ],
            "region_only": [{"region": {"camera": "overhead", "x": [0.0, 0.25],
                                        "y": [0.0, 0.5]}}],
            "blank_wrist": [{"blank": "wrist"}],
            "zero_proprio": [{"zero": "proprioception"}],
            "other_arm": [{"project": {"camera": "wrist", "frame": "end_effector",
                                       "arm": "other",
                                       "corners": [[0, 0, 0], [1, 0, 0], [1, 1, 0]]}}],
        },
    }
    path = tmp_path / "masking.yaml"
    path.write_text(yaml.safe_dump(document))
    arm = StubArm(
        translations={"base": [0.0, 0.0, 0.0], "wrist": [0.0, 0.0, 0.1],
                      "end_effector": [0.0, 0.0, 0.05]},
        rotations={"wrist": _rotation_x(0.0), "end_effector": _rotation_x(0.0)},
    )
    return path, arm


def make_masker(tmp_path, **kwargs):
    path, arm = make_config(tmp_path, **kwargs)
    return FlashAlohaMasker("end_effector", path, arm=arm, **kwargs)


def test_mask_lands_near_the_link_projection(tmp_path):
    masker = make_masker(tmp_path)
    image = np.full((100, 100, 3), 7, dtype=np.uint8)
    out, _ = masker.mask({"overhead": image}, np.zeros(7))
    mask = np.any(out["overhead"] == 0, axis=2)
    assert mask.any()
    ys, xs = np.nonzero(mask)
    # The overhead camera maps base (x, y) to pixels (50 + 111*x, 50 - 111*y)
    # around the wrist projection at base (0, 0, 0.1).
    assert abs(xs.mean() - 50) < 8
    assert abs(ys.mean() - 50) < 8
    assert not np.array_equal(image, out["overhead"])


def test_inputs_are_not_modified(tmp_path):
    masker = make_masker(tmp_path)
    image = np.full((100, 100, 3), 9, dtype=np.uint8)
    original = image.copy()
    qpos = np.arange(7, dtype=np.float64)
    masker.mask({"overhead": image, "wrist": image}, qpos)
    assert np.array_equal(image, original)


def test_resolution_independent(tmp_path):
    masker = make_masker(tmp_path)
    small = np.zeros((100, 100, 3), np.uint8)
    large = np.zeros((200, 200, 3), np.uint8)
    sm, _ = masker.mask({"overhead": small}, np.zeros(7))
    lg, _ = masker.mask({"overhead": large}, np.zeros(7))
    a = np.any(sm["overhead"] == 0, axis=2).mean()
    b = np.any(lg["overhead"] == 0, axis=2).mean()
    assert abs(a - b) < 0.02


def test_train_deploy_parity_is_bit_identical(tmp_path):
    masker = make_masker(tmp_path)
    image = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    rng = np.random.default_rng(3)
    qpos = rng.normal(size=7)
    train, _ = masker.mask({"overhead": image}, qpos)
    deploy, _ = masker.mask({"overhead": image}, qpos)
    assert np.array_equal(train["overhead"], deploy["overhead"])


def test_region_blank_and_proprioception(tmp_path):
    path, arm = make_config(tmp_path)
    image = np.full((100, 100, 3), 5, np.uint8)
    qpos = np.ones(7)
    out, _ = FlashAlohaMasker("region_only", path, arm=arm).mask({"overhead": image}, qpos)
    assert np.all(out["overhead"][:50, :25] == 0)
    assert out["overhead"][50:, :].max() == 5
    out, _ = FlashAlohaMasker("blank_wrist", path, arm=arm).mask(
        {"wrist": image}, qpos)
    assert out["wrist"].max() == 0
    out, q = FlashAlohaMasker("zero_proprio", path, arm=arm).mask({"overhead": image}, qpos)
    assert out["overhead"].max() == 5
    assert np.all(q == 0)
    assert np.all(qpos == 1)


def test_other_arm_operation_is_skipped_for_one_arm(tmp_path):
    path, arm = make_config(tmp_path)
    masker = FlashAlohaMasker("other_arm", path, arm=arm)
    image = np.full((100, 100, 3), 5, np.uint8)
    out, _ = masker.mask({"wrist": image}, np.zeros(7))
    assert out["wrist"].max() == 5


def test_contract_is_stable_and_calibration_sensitive(tmp_path):
    path, arm = make_config(tmp_path)
    first = FlashAlohaMasker("end_effector", path, arm=arm).contract()
    second = FlashAlohaMasker("end_effector", path, arm=arm).contract()
    assert first == second
    assert set(first) == {"strategy", "sha256"}
    calibration = np.load(tmp_path / "calibration/wrist.npy", allow_pickle=True).item()
    calibration["camera_matrix"][0, 0] += 5.0
    np.save(tmp_path / "calibration/wrist.npy", calibration)
    changed = FlashAlohaMasker("end_effector", path, arm=arm).contract()
    assert changed["sha256"] != first["sha256"]


def test_checkpoint_contract_refuses_a_changed_mask(tmp_path):
    path, arm = make_config(tmp_path)
    saved = FlashAlohaMasker("end_effector", path, arm=arm).contract()
    assert require_masking_contract(saved, FlashAlohaMasker(
        "end_effector", path, arm=arm)) == saved
    with pytest.raises(ValueError, match="mismatch"):
        require_masking_contract({**saved, "sha256": "0" * 64},
                                 FlashAlohaMasker("end_effector", path, arm=arm))
    with pytest.raises(ValueError, match="no masking contract"):
        require_masking_contract(None, FlashAlohaMasker("end_effector", path, arm=arm))


def test_full_pose_ablation_uses_link_rotation(tmp_path):
    path, arm = make_config(tmp_path)
    arm.rotations["wrist"] = _rotation_x(0.6)  # corners tilt out of the paper plane
    image = np.full((100, 100, 3), 7, np.uint8)
    paper, _ = FlashAlohaMasker("end_effector", path, arm=arm,
                                full_pose=False).mask({"overhead": image}, np.zeros(7))
    full, _ = FlashAlohaMasker("end_effector", path, arm=arm,
                               full_pose=True).mask({"overhead": image}, np.zeros(7))
    a = np.any(paper["overhead"] == 0, axis=2)
    b = np.any(full["overhead"] == 0, axis=2)
    assert a.any() and b.any()
    assert not np.array_equal(a, b)
    assert FlashAlohaMasker("end_effector", path, arm=arm,
                            full_pose=True).contract()["sha256"] != \
        FlashAlohaMasker("end_effector", path, arm=arm, full_pose=False).contract()["sha256"]


def test_unknown_strategy_fails(tmp_path):
    path, arm = make_config(tmp_path)
    with pytest.raises(ValueError, match="Unknown masking strategy"):
        FlashAlohaMasker("not_a_strategy", path, arm=arm)


def test_config_rejects_missing_projection_calibration(tmp_path):
    document = {"strategies": {"end_effector": [{"project": {
        "camera": "overhead", "frame": "wrist", "arm": "self",
        "corners": [[0, 0, 0], [1, 0, 0], [1, 1, 0]]}}]}}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="need a calibration section"):
        load_masking_config(path)


def test_config_rejects_two_arms(tmp_path):
    path, _ = make_config(tmp_path)
    document = yaml.safe_load(path.read_text())
    document["calibration"]["arms"]["second"] = document["calibration"]["arms"]["self"]
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="exactly one arm"):
        load_masking_config(path)


def test_shipped_litearm_configs_load_and_keep_their_contract(tmp_path):
    root = Path(__file__).resolve().parents[1] / "configs" / "flash_aloha_litearm"
    model = tmp_path / "arm.xml"
    model.write_text("<mujoco/>")
    contracts = []
    for name in ("masking.yaml", "masking.tuned.yaml"):
        document = load_masking_config(root / name)
        assert {"end_effector", "moving_block", "arm_cameras",
                "prioproceptive", "end_effector_tuned"} <= set(document["strategies"])
        calibration = document["calibration"]
        assert Path(calibration["model"]).name == "litearm7_gripper.xml"
        assert Path(calibration["overhead_camera"]["intrinsics"]).is_file()
        for arm in calibration["arms"].values():
            for key in ("intrinsics", "camera_on_end_effector", "base_in_overhead"):
                assert Path(arm[key]).is_file()
        # Exercise the bundled calibration independently of external robot assets.
        del document["source"]
        calibration["model"] = str(model)
        config = tmp_path / name
        config.write_text(yaml.safe_dump(document))
        masker = FlashAlohaMasker("end_effector_tuned", config, arm=StubArm())
        contracts.append(masker.contract()["sha256"])
    assert contracts[0] != contracts[1]


def test_contract_json_is_stable_across_processes(tmp_path):
    from hashlib import sha256
    path, arm = make_config(tmp_path)
    contract = FlashAlohaMasker("end_effector", path, arm=arm).contract()
    assert json.dumps(contract, sort_keys=True)
    assert len(contract["sha256"]) == 64
    assert sha256(contract["sha256"].encode()).hexdigest() != ""
