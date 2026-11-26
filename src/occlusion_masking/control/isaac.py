"""Feedback conditions for grasp and release gates in the Isaac controller."""

CONTACT_MIN_N = 0.03
GATE_STABLE_FRAMES = 3
GATE_TIMEOUT_S = 1.2


def gripper_gate_ready(gate, jaw_opening, contact_n):
    if gate == "grasp":
        return jaw_opening.max() <= 0.48 and contact_n.min() >= CONTACT_MIN_N
    return jaw_opening.min() >= 0.78 and contact_n.max() < CONTACT_MIN_N
