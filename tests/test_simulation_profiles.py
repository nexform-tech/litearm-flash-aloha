import numpy as np

from occlusion_masking.control.trajectory import sample_joint_path
from occlusion_masking.simulation_hand import hand_faces, hand_surface
from occlusion_masking.simulation_trajectory import (
    MAX_ACCEL_RAD_S2,
    MAX_SPEED_RAD_S,
    PHASES,
    grasp_contact_checks,
    sample_trajectory,
)


def test_retiming_blends_motion_within_bounds_and_keeps_contact_dwells():
    fps = 30
    span = 1.14
    initial = np.zeros(7)
    arm_targets = [0.30, 0.60, 0.60, 0.60, 0.60, 0.67, 0.89, 1.0, 1.0, 1.15]
    openings = [1.0, 0.55, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    joints = np.column_stack((arm_targets, np.zeros((len(PHASES), 6))))
    waypoints = [(0.2, q, opening) for q, opening in zip(joints, openings, strict=True)]
    actions, phases = sample_trajectory(initial, 1.0, waypoints, fps, span, (0.2,) * len(PHASES))
    frames = np.vstack((np.r_[initial, span], actions))
    assert tuple(phases[np.r_[True, phases[1:] != phases[:-1]]]) == PHASES
    assert phases.shape == (len(actions),)
    assert np.all(np.abs(np.diff(frames, axis=0)) * fps <= MAX_SPEED_RAD_S)
    assert np.all(np.abs(np.diff(frames, n=2, axis=0)) * fps**2 <= MAX_ACCEL_RAD_S2)
    for phase, previous_q, target_q, target_open in zip(
        PHASES, np.r_[0.0, arm_targets[:-1]], arm_targets, openings, strict=True,
    ):
        samples = actions[phases == phase]
        np.testing.assert_array_equal(samples[-1], [target_q, 0, 0, 0, 0, 0, 0, target_open * span])
        assert np.all((min(previous_q, target_q) <= samples[:, 0]) & (samples[:, 0] <= max(previous_q, target_q)))
    boundary = np.flatnonzero(phases == "descend")[0]
    assert (actions[boundary + 1, 0] - actions[boundary - 1, 0]) * fps / 2 > 0.20
    assert np.all(actions[phases == "hover", 7] == span)
    approach = actions[np.isin(phases, ("descend", "settle")), 7]
    assert 0.55 * span <= approach.min() <= approach.max() < span
    assert np.all(np.diff(approach) <= 0)
    assert np.all(actions[np.isin(phases, ("settle", "close", "hold")), 0] == 0.60)
    assert np.all(actions[phases == "open", 0] == 1.0)


def test_grasp_contact_requires_clear_approach_and_both_jaws_at_start_of_lift():
    phases = np.array(["hover", "descend", "settle", "close", "hold", "lift", "lift"])
    jaw_contact = np.array([[False, False]] * 3 + [[True, False]] + [[True, True]] * 3)
    assert grasp_contact_checks(phases, jaw_contact) == {
        "jaw_contact_before_close": False,
        "both_jaws_at_lift": True,
    }
    jaw_contact[1, 0] = True
    jaw_contact[5, 1] = False
    assert grasp_contact_checks(phases, jaw_contact) == {
        "jaw_contact_before_close": True,
        "both_jaws_at_lift": False,
    }
    assert not grasp_contact_checks(phases[:5], jaw_contact[:5])["both_jaws_at_lift"]


def test_bus_table_path_blends_waypoints_with_channel_specific_limits():
    rate_hz = 1000
    knots = np.array([[0, 0], [0.16, 0.007], [0.32, 0.015], [0.49, 0.020]])
    speed, accel = np.array([2.05, 0.05]), np.array([8.0, 0.18])
    samples, counts = sample_joint_path(knots, (0.08, 0.08, 0.08), rate_hz, speed, accel)
    target = np.vstack((knots[0], samples))
    np.testing.assert_array_equal(target[np.cumsum(counts)], knots[1:])
    assert np.all(np.abs(np.diff(target, axis=0)) * rate_hz <= speed)
    assert np.all(np.abs(np.diff(target, n=2, axis=0)) * rate_hz**2 <= accel)
    for boundary in np.cumsum(counts)[:-1]:
        assert (target[boundary + 1, 0] - target[boundary - 1, 0]) * rate_hz / 2 > 0.2


def test_hand_topology_and_wrist_remain_stable_while_digits_flex():
    open_points, open_normals = hand_surface(1.0)
    half_points, half_normals = hand_surface(0.5)
    closed_points, closed_normals = hand_surface(0.25)
    triangles = hand_faces()
    assert triangles.min() == 0 and triangles.max() == len(open_points) - 1
    assert open_points.shape == half_points.shape == closed_points.shape
    for normals in (open_normals, half_normals, closed_normals):
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(open_points[:10], closed_points[:10])
    # The last vertex caps the thumb tip; the other fingertips flex too.
    assert np.linalg.norm(open_points[-1] - closed_points[-1]) > 0.025
    assert np.max(np.linalg.norm(half_points - open_points, axis=1)) > 0.025
    np.testing.assert_allclose(hand_surface(2)[0], open_points)
    nearby = hand_surface(0.25 + 0.001)[0]
    assert np.max(np.linalg.norm(nearby - closed_points, axis=1)) < 0.00015
