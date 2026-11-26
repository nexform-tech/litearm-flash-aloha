"""Compatibility imports for control.trajectory."""

from .control.trajectory import (
    APPROACH_PHASES,
    FINISH_SETTLE_S,
    MAX_ACCEL_RAD_S2,
    MAX_SPEED_RAD_S,
    PHASE_DURATIONS_S,
    PHASES,
    TRAJECTORY_PROFILE,
    grasp_contact_checks,
    sample_trajectory,
)

__all__ = [
    "APPROACH_PHASES",
    "FINISH_SETTLE_S",
    "MAX_ACCEL_RAD_S2",
    "MAX_SPEED_RAD_S",
    "PHASE_DURATIONS_S",
    "PHASES",
    "TRAJECTORY_PROFILE",
    "grasp_contact_checks",
    "sample_trajectory",
]
