import numpy as np

from occlusion_masking.simulation_trajectory import (
    MAX_ACCEL_RAD_S2,
    MAX_SPEED_RAD_S,
    PHASES,
    sample_trajectory,
)


def test_retiming_blends_motion_within_bounds_and_keeps_contact_dwells():
    fps = 30
    span = 1.14
    initial = np.zeros(7)
    arm_targets = [0.30, 0.60, 0.60, 0.60, 0.60, 0.67, 0.89, 1.0, 1.0, 1.15, 0.0]
    openings = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    joints = np.column_stack((arm_targets, np.zeros((len(PHASES), 6))))
    waypoints = [(0.2, q, opening) for q, opening in zip(joints, openings, strict=True)]
    actions, phases = sample_trajectory(initial, 1.0, waypoints, fps, span)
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
    assert np.all(actions[np.isin(phases, ("settle", "close", "hold")), 0] == 0.60)
    assert np.all(actions[phases == "open", 0] == 1.0)
