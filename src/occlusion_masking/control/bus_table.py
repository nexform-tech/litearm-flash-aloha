"""Plan and execute the scripted MuJoCo bus-table pilot."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .trajectory import MAX_ACCEL_RAD_S2, MAX_SPEED_RAD_S, sample_joint_path


ORDER = ("plate", "spoon", "bowl", "mug")
PAD_OFFSET_M = 0.096735
OPEN_SLIDE_M = 0.001
CLOSED_SLIDE_M = 0.0426
MAX_SPEED = np.r_[MAX_SPEED_RAD_S[:7], 0.16]
MAX_ACCEL = np.r_[MAX_ACCEL_RAD_S2[:7], 1.1]
ARM_KP = np.array([260, 260, 150, 150, 50, 50, 50])
ARM_KD = np.array([5, 5, 4, 5, 2.5, 2.5, 2.5])
GRIP_LOAD_PHASES = ("close", "lift", "carry", "lower")
RIM_GRIP_FEEDFORWARD = 0.75  # Motor command equivalent to 7.5 N at gear 10.


class PilotError(RuntimeError):
    """The simulated motion did not satisfy a pickup or placement check."""


def _tcp_target(site) -> tuple[np.ndarray, np.ndarray]:
    rotation = site.xmat.reshape(3, 3).copy()
    return site.xpos - PAD_OFFSET_M * rotation[:, 2], rotation


def _topdown(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])


def plan_pick(kinematics, model, data, name: str, start_q, spec, rim_clearance_m: float):
    """Generate approach, carry, and exit paths from the measured scene."""
    grasp, grasp_rot = _tcp_target(data.site(f"{name}_grasp"))
    release, release_rot = _tcp_target(data.site(f"{name}_release"))
    slide = spec["grasp"]["approach_slide_m"]
    release_slide = spec["release"].get("open_slide_m", OPEN_SLIDE_M)
    hover = grasp + [0, 0, 0.045 if name == "mug" else 0.040]
    lift = grasp + [0, 0, 0.040]
    rim_z = data.geom("basket_wall_xp").xpos[2] + model.geom("basket_wall_xp").size[2]
    above_bin = release.copy()
    above_bin[2] = max(
        release[2], rim_z + rim_clearance_m + model.site(f"{name}_grasp").pos[2] + PAD_OFFSET_M,
    ) + 0.010
    bridge = np.array([0.275, -0.137, above_bin[2]])
    yaw = math.atan2(grasp_rot[1, 0], grasp_rot[0, 0])
    release_yaw = math.atan2(release_rot[1, 0], release_rot[0, 0])
    yaw_delta = math.remainder(release_yaw - yaw, math.tau)
    seed = np.asarray(start_q)

    def waypoint(phase, position, rotation, opening, duration):
        nonlocal seed
        q, solved = kinematics.ik(
            position, rotation, seed, max_iter=320, damping=0.055, tol_pos=0.00018, tol_rot=0.0006,
        )
        if not solved:
            raise PilotError(f"{name} IK failed in {phase} at {np.round(position, 4).tolist()}")
        seed = np.asarray(q)
        return phase, np.r_[seed, opening], duration

    approach = [
        waypoint("hover", hover, grasp_rot, OPEN_SLIDE_M, 0.95),
        waypoint("descend", grasp, grasp_rot, slide, 0.50 if name != "mug" else 0.65),
    ]
    carry = [waypoint("lift", lift, grasp_rot, CLOSED_SLIDE_M, 0.42)]
    # Intermediate IK poses keep the carry above the other objects. The
    # retimer treats the full sequence as one motion.
    for index, (start, end) in enumerate(((lift, bridge), (bridge, above_bin))):
        for fraction in (0.25, 0.50, 0.75, 1.0):
            position = (1 - fraction) * start + fraction * end
            rotation = _topdown(yaw + (index + fraction) * 0.5 * yaw_delta)
            carry.append(waypoint("carry", position, rotation, CLOSED_SLIDE_M, 0.18))
    carry.append(waypoint("lower", release, release_rot, CLOSED_SLIDE_M, 0.34))
    retreat = []
    if "rim" in spec["grasp"]:
        clear_mouth = release + [0, 0, 0.030]
        retreat.append(waypoint("extract", clear_mouth, release_rot, release_slide, 0.24))
    retreat.append(waypoint("retreat", above_bin, release_rot, release_slide, 0.34))
    return approach, carry, retreat


class BusTablePilot:
    """Run retimed reference positions with simulated pad-contact gates."""

    def __init__(self, model, data, config, kinematics, observe):
        self.model, self.data = model, data
        self.config, self.kinematics, self.observe = config, kinematics, observe
        self.rate_hz = round(1.0 / model.opt.timestep)
        self.home = np.asarray(config["robot"]["home_q_rad"])
        self.command = np.r_[self.home, config["robot"]["gripper_opening_m"]]
        self.pads = [model.geom(f"grip_finger_{side}_col_pad").id for side in ("right", "left")]
        self.rim_bodies = {
            model.body(name).id for name, spec in config["objects"].items() if "rim" in spec["grasp"]
        }
        self.floor = model.geom("basket_floor").id
        self.geom_names = [model.geom(index).name for index in range(model.ngeom)]
        self.arm_geoms = {index for index, name in enumerate(self.geom_names) if name.startswith(("Link", "grip_"))}
        self.contact_force = np.empty(6)
        self.forces = np.zeros(2)
        self.contact_points = []
        self.supported = set()
        self.loaded_steps = self.clear_steps = 0
        self.gate_steps = math.ceil(0.024 * self.rate_hz)
        self.events = []
        self.carry_knots_rad_s = []

    def _step(self, command, phase, target_body=None, allow_pad_contact=False):
        model, data = self.model, self.data
        self.command = command
        data.ctrl[:7] = np.clip(
            data.qfrc_bias[:7] + ARM_KP * (command[:7] - data.qpos[:7]) - ARM_KD * data.qvel[:7], -60, 60,
        )
        grip_command = 100 * (command[7] - data.qpos[7]) - 2 * data.qvel[7]
        if target_body in self.rim_bodies and phase in GRIP_LOAD_PHASES:
            # Ramp the holding effort at the end of commanded closure, after insertion.
            grip_command += RIM_GRIP_FEEDFORWARD * np.clip((command[7] - 0.035) / (CLOSED_SLIDE_M - 0.035), 0, 1)
        data.ctrl[7] = np.clip(grip_command, -1.5, 1.5)
        mujoco.mj_step(model, data)
        self.forces.fill(0)
        self.contact_points = []
        self.supported.clear()
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            first, second = int(contact.geom1), int(contact.geom2)
            if self.floor in (first, second):
                other = second if first == self.floor else first
                self.supported.add(int(model.geom_bodyid[other]))
            if first not in self.arm_geoms and second not in self.arm_geoms:
                continue
            mujoco.mj_contactForce(model, data, index, self.contact_force)
            force = float(self.contact_force[0])
            if force < 0.10:
                continue
            for pad, other in ((first, second), (second, first)):
                if pad in self.pads and model.geom_bodyid[other] == target_body and allow_pad_contact:
                    self.forces[self.pads.index(pad)] += force
                    body = data.body(target_body)
                    local = (contact.pos - body.xpos) @ body.xmat.reshape(3, 3)
                    self.contact_points.append({"pad": self.geom_names[pad], "local_m": local.tolist()})
                    break
            else:
                names = (self.geom_names[first], self.geom_names[second])
                raise PilotError(f"{phase} contact {names} at {data.time:.3f} s ({force:.2f} N)")
        self.loaded_steps = self.loaded_steps + 1 if np.all(self.forces >= 0.8) else 0
        self.clear_steps = self.clear_steps + 1 if not self.forces.any() else 0
        self.observe(phase, target_body, data, command, self.forces)

    def _follow(self, waypoints, target_body=None, allow_pad_contact=False):
        phases, knots, times = zip(*waypoints, strict=True)
        actions, counts = sample_joint_path(
            np.vstack((self.command, knots)), times, self.rate_hz, MAX_SPEED, MAX_ACCEL,
        )
        offset = 0
        for phase, count in zip(phases, counts, strict=True):
            for command in actions[offset:offset + count]:
                self._step(command, phase, target_body, allow_pad_contact)
            offset += count
            if phase == "carry" and offset < len(actions):
                speed = np.max(np.abs(actions[offset, :7] - actions[offset - 1, :7])) * self.rate_hz
                self.carry_knots_rad_s.append(float(speed))

    def _wait_for_gate(self, phase, body_id, loaded: bool):
        for _ in range(math.ceil(0.30 * self.rate_hz)):
            stable = self.loaded_steps if loaded else self.clear_steps
            if stable >= self.gate_steps:
                return
            self._step(self.command, phase, body_id, allow_pad_contact=True)
        raise PilotError(f"{phase} contact gate timed out at {self.data.time:.3f} s")

    def _rim_grasp(self, name: str, body_id: int, grasp: dict) -> dict:
        """Confirm that the loaded pads straddle the same mouth wall."""
        rim = grasp["rim"]
        center = np.asarray(rim["center_xy_m"])
        edge = np.asarray(grasp["pad_center_m"][:2]) - center
        radius = np.linalg.norm(edge)
        radial = edge / radius
        tangent = np.array([-radial[1], radial[0]])
        body = self.data.body(body_id)
        rotation = body.xmat.reshape(3, 3)
        pad_xyz = (self.data.geom_xpos[self.pads] - body.xpos) @ rotation
        pad_side = (pad_xyz[:, :2] - center) @ radial - radius
        inner = int(np.argmin(pad_side))
        outside = 1 - inner
        pad_id = self.pads[inner]
        pad_axes = self.data.geom_xmat[pad_id].reshape(3, 3)
        pad_tip_z = pad_xyz[inner, 2] - np.abs(rotation[:, 2] @ pad_axes) @ self.model.geom_size[pad_id]
        depth = float(rim["height_m"] - pad_tip_z)
        if not pad_side[inner] < 0 < pad_side[outside] or depth < 0.005:
            raise PilotError(f"{name} pads do not straddle the rim with sufficient insertion")
        points = np.asarray([item["local_m"] for item in self.contact_points])
        offsets = points[:, :2] - center
        if (np.any(np.abs(offsets @ radial - radius) > 0.008)
                or np.any(np.abs(offsets @ tangent) > 0.016)
                or np.any(np.abs(points[:, 2] - rim["height_m"]) > 0.022)):
            raise PilotError(f"{name} pad contact outside the selected rim section")
        return {
            "inner_pad": self.geom_names[pad_id],
            "outer_pad": self.geom_names[self.pads[outside]],
            "inner_tip_depth_m": depth,
            "pad_center_radial_offsets_m": pad_side.tolist(),
        }

    def pick(self, name: str):
        body_id = self.model.body(name).id
        spec = self.config["objects"][name]
        approach, carry, retreat = plan_pick(
            self.kinematics, self.model, self.data, name, self.command[:7], spec,
            self.config["basket"]["release_clearance_m"],
        )
        self._follow(approach, body_id)
        self._follow([("close", np.r_[self.command[:7], CLOSED_SLIDE_M], 0.35)], body_id, True)
        self._wait_for_gate("close", body_id, loaded=True)
        grasp = spec["grasp"]
        rim = self._rim_grasp(name, body_id, grasp) if "rim" in grasp else None
        self.events.append({
            "object": name, "phase": "grasped", "time_s": self.data.time,
            "forces_n": self.forces.tolist(), "contacts": self.contact_points.copy(),
            "rim_grasp": rim,
        })
        self._follow(carry, body_id, True)
        if not np.all(self.forces > 0):
            raise PilotError(f"{name} lost pad contact on the way to the basket")
        release_slide = spec["release"].get("open_slide_m", OPEN_SLIDE_M)
        self._follow([("open", np.r_[self.command[:7], release_slide], 0.44)], body_id, True)
        self._wait_for_gate("open", body_id, loaded=False)
        self.events.append({"object": name, "phase": "released", "time_s": self.data.time})
        self._follow([*retreat, ("transit", np.r_[self.home, OPEN_SLIDE_M], 0.85)])

    def settle(self, names, timeout_s: float):
        """Measure bounded pose drift while the basket floor supports all items."""
        bodies = [self.model.body(name).id for name in names]
        joint_poses = [self.data.joint(f"{name}_free").qpos for name in names]
        anchor = None
        steady = 0
        for _ in range(math.ceil(timeout_s * self.rate_hz)):
            self._step(self.command, "settle")
            if not all(body in self.supported and self.data.xmat[body, -1] > 0 for body in bodies):
                anchor = None
                steady = 0
                continue
            poses = np.stack(joint_poses)
            if (anchor is None or np.any(np.linalg.norm(poses[:, :3] - anchor[:, :3], axis=1) >= 0.0005)
                    or np.any(np.abs(np.sum(poses[:, 3:] * anchor[:, 3:], axis=1)) <= math.cos(math.radians(0.5)))):
                anchor = poses
                steady = 0
                continue
            steady += 1
            if steady >= math.ceil(0.12 * self.rate_hz):
                return
        raise PilotError(f"objects did not settle inside the basket: {', '.join(names)}")

    def prepare(self):
        for _ in range(math.ceil(0.35 * self.rate_hz)):
            self._step(self.command, "reset")
