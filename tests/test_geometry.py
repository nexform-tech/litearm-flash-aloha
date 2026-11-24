import numpy as np
import pytest

from occlusion_masking.geometry import (
    Camera, PlanarArm, make_transform, rotation_z, sphere_visibility_fraction,
    transform_inverse, transform_points,
)
from occlusion_masking.synth import SynthConfig


def test_identity_transform():
    T = make_transform()
    p = np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(transform_points(T, p), p)


def test_rigid_inverse_roundtrip():
    T = make_transform(rotation_z(0.4), (0.1, -0.2, 0.3))
    p = np.random.default_rng(0).normal(size=(20, 3))
    assert np.allclose(transform_points(transform_inverse(T), transform_points(T, p)), p)


def test_camera_center_and_extent():
    cfg = SynthConfig()
    cam = cfg.camera()
    center = cam.project(np.array([[0.0, 0.0, 0.0]]))[0]
    assert np.allclose(center, [64.0, 64.0], atol=1e-6)
    corner = cam.project(np.array([[0.25, 0.25, 0.0]]))[0]
    assert np.allclose(corner, [128.0, 0.0], atol=1e-6)
    corner2 = cam.project(np.array([[-0.25, -0.25, 0.0]]))[0]
    assert np.allclose(corner2, [0.0, 128.0], atol=1e-6)


def test_camera_scaled_preserves_relative_position():
    cfg = SynthConfig()
    cam = cfg.camera()
    p = np.array([[0.1, -0.05, 0.0]])
    uv = cam.project(p)[0]
    uv2 = cam.scaled(256, 256).project(p)[0]
    assert np.allclose(uv2, uv * 2.0, atol=1e-6)


def test_arm_ik_roundtrip():
    arm = PlanarArm(base=(0.0, -0.24), link1=0.21, link2=0.21)
    for target in ([0.1, 0.0], [-0.1, -0.05], [0.0, 0.05]):
        q = arm.inverse(target)
        ee = arm.end_effector(q)
        assert np.allclose(ee[:2], target, atol=1e-6)


def test_arm_out_of_reach():
    arm = PlanarArm()
    with pytest.raises(ValueError):
        arm.inverse([1.0, 1.0])


def test_sphere_visibility_decreases_as_camera_moves_forward():
    from occlusion_masking.synth import SynthConfig
    from occlusion_masking.geometry import Camera, make_transform

    x_cam = np.array([1.0, 0.0, 0.0])
    y_cam = np.array([0.0, 0.0, -1.0])
    z_cam = np.array([0.0, 1.0, 0.0])
    R = np.stack([x_cam, y_cam, z_cam], axis=1)
    K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
    center = np.array([0.0, 0.0, 0.02])
    fractions = []
    for offset in (-0.06, 0.0, 0.06):
        cam = Camera(K=K, width=640, height=480,
                     T_world_camera=make_transform(R, center + offset * z_cam))
        fractions.append(sphere_visibility_fraction(cam, center, 0.03, n=512))
    assert fractions[0] > fractions[1] > fractions[2]
    assert fractions[0] > 0.8
    assert fractions[2] < 0.05
