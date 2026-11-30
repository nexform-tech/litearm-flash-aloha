"""Time and sample the scripted pick-and-place references used by both simulators."""
from __future__ import annotations

import numpy as np


PHASES = ("hover", "descend", "settle", "close", "hold", "lift", "carry", "lower", "open", "retreat")
APPROACH_PHASES = ("hover", "descend", "settle")
PHASE_DURATIONS_S = (0.60, 0.40, 0.04, 0.32, 0.10, 0.41, 0.61, 0.40, 0.56, 0.60)
TRAJECTORY_PROFILE = "preclose_quintic_v4"
MAX_SPEED_RAD_S = np.array([2.05] * 7 + [3.40])
MAX_ACCEL_RAD_S2 = np.array([8.0] * 7 + [17.0])
FINISH_SETTLE_S = 0.10


def grasp_contact_checks(phases: np.ndarray, jaw_contact: np.ndarray) -> dict[str, bool]:
    """Evaluate jaw contact from observations recorded before each command."""
    lift = np.flatnonzero(phases == "lift")
    return {
        "jaw_contact_before_close": bool(jaw_contact[np.isin(phases, APPROACH_PHASES)].any()),
        "both_jaws_at_lift": bool(lift.size and jaw_contact[lift[0]].all()),
    }


def sample_trajectory(
    initial_joints: np.ndarray,
    initial_opening: float,
    waypoints: list,
    fps: int,
    gripper_span_rad: float,
    durations: tuple[float, ...] = PHASE_DURATIONS_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Return absolute 8-channel commands and a phase per sample.

    Positions and the gripper command are in radians. The continuous quintic
    reference joins each segment with shared velocity and zero acceleration.
    Componentwise monotone interpolation keeps joint targets within their
    endpoint bounds.
    """
    _, joints, openings = zip(*waypoints, strict=True)
    durations = np.asarray(durations, dtype=float)
    knots = np.column_stack((
        np.vstack((initial_joints, joints)),
        np.asarray((initial_opening, *openings)) * gripper_span_rad,
    ))
    if (knots.shape != (len(PHASES) + 1, 8) or durations.shape != (len(PHASES),)
            or not np.isfinite(durations).all() or np.any(durations <= 0)
            or fps <= 0 or not np.isfinite(gripper_span_rad) or gripper_span_rad <= 0
            or not np.isfinite(knots).all() or np.any(knots[:, 7] < 0)
            or np.any(knots[:, 7] > gripper_span_rad)):
        raise ValueError("invalid scripted joint or gripper waypoints")
    actions, frames = sample_joint_path(knots, durations, fps, MAX_SPEED_RAD_S, MAX_ACCEL_RAD_S2)
    # Record the measured end of the deceleration after the final command.
    # The observation in each row precedes that row's position target.
    finish_frames = round(FINISH_SETTLE_S * fps)
    finish = np.repeat(knots[-1][None], finish_frames, axis=0)
    frames[-1] += finish_frames
    return np.concatenate((actions, finish)), np.repeat(PHASES, frames)


def sample_joint_path(knots, durations, rate_hz, max_speed, max_accel) -> tuple[np.ndarray, np.ndarray]:
    """Blend a bounded position path and return samples and per-segment counts.

    Position and limit units are per channel. Repeated positions create
    stationary intervals. Compatible slopes at adjoining knots share a
    tangent, the continuous reference has zero acceleration at every knot,
    and the path endpoints have zero velocity.
    """
    knots = np.asarray(knots, dtype=float)
    durations = np.asarray(durations, dtype=float)
    max_speed = np.asarray(max_speed, dtype=float)
    max_accel = np.asarray(max_accel, dtype=float)
    if (knots.ndim != 2 or knots.shape[0] < 2 or knots.shape[1] == 0
            or durations.shape != (len(knots) - 1,)
            or max_speed.shape != (knots.shape[1],) or max_accel.shape != (knots.shape[1],)
            or not np.isfinite(rate_hz) or rate_hz <= 0 or not np.isfinite(knots).all()
            or any(not np.isfinite(values).all() or np.any(values <= 0)
                   for values in (durations, max_speed, max_accel))):
        raise ValueError("invalid joint path samples or limits")
    frames = np.maximum(1, np.rint(durations * rate_hz).astype(int))
    delta = np.diff(knots, axis=0)
    for _ in range(12):
        seconds = frames / rate_hz
        slopes = delta / seconds[:, None]
        left, right = slopes[:-1], slopes[1:]
        velocities = np.zeros_like(knots)
        velocities[1:-1] = np.where(
            (left * right > 0),
            1.20 * np.copysign(np.minimum(np.abs(left), np.abs(right)), left),
            0.0,
        )
        # With the selected tangents the derivative's Bernstein coefficients
        # all have the direction of the segment displacement.
        start = velocities[:-1] * seconds[:, None]
        end = velocities[1:] * seconds[:, None]
        c3 = 10 * delta - 6 * start - 4 * end
        c4 = -15 * delta + 8 * start + 7 * end
        c5 = 6 * delta - 3 * start - 3 * end
        u = np.linspace(0.0, 1.0, 65)[:, None, None]
        v = (start + u**2 * (3 * c3 + u * (4 * c4 + u * 5 * c5))) / seconds[:, None]
        a = u * (6 * c3 + u * (12 * c4 + u * 20 * c5)) / seconds[:, None]**2
        # For a twice differentiable polynomial, the peak between sampled
        # points is bounded by the endpoint maxima plus half a grid step
        # times a bound on the next derivative.
        jerk_control = np.stack((
            6 * c3, 6 * c3 + 12 * c4, 6 * c3 + 24 * c4 + 60 * c5,
        ))
        jerk_bound = np.abs(jerk_control).max(axis=0) / seconds[:, None]**3
        accel_bound = np.abs(a).max(axis=0) + jerk_bound * seconds[:, None] / 128
        speed_bound = np.abs(v).max(axis=0) + accel_bound * seconds[:, None] / 128
        stretch = np.maximum(
            (speed_bound / max_speed).max(axis=1),
            np.sqrt((accel_bound / max_accel).max(axis=1)),
        )
        if np.all(stretch <= 1):
            break
        frames = np.ceil(frames * np.maximum(1, stretch)).astype(int)
    else:
        raise RuntimeError("trajectory retiming did not converge")

    actions = []
    for index, count in enumerate(frames):
        u = np.arange(1, count + 1)[:, None] / count
        segment = knots[index] + u * start[index] + u**3 * (c3[index] + u * (c4[index] + u * c5[index]))
        segment[-1] = knots[index + 1]
        actions.append(segment)
    return np.concatenate(actions), frames
