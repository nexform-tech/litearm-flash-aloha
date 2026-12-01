"""Plan and execute the scripted MuJoCo bus-table pilot."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .bus_table_route import (
    CARRY_RISE_M,
    EMPTY_RISE_M,
    HOVER_HEIGHT_M,
    OPEN_SLIDE_M,
    DropTarget,
    basket_candidates,
    lift_height_m,
    rank_routes,
    tool_target,
    transfer_samples,
)
from .trajectory import MAX_ACCEL_RAD_S2, MAX_SPEED_RAD_S, sample_joint_path


ITEMS = ("plate", "spoon", "bowl", "mug")
CLOSED_SLIDE_M = 0.0426
MAX_SPEED = np.r_[MAX_SPEED_RAD_S[:7], 0.16]
MAX_ACCEL = np.r_[MAX_ACCEL_RAD_S2[:7], 1.1]
ARM_KP = np.array([260, 260, 150, 150, 50, 50, 50])
ARM_KD = np.array([5, 5, 4, 5, 2.5, 2.5, 2.5])
GRIP_LOAD_PHASES = ("close", "lift", "carry", "lower")
RIM_GRIP_FEEDFORWARD = 0.75  # Motor command equivalent to 7.5 N at gear 10.
WRIST_HALF_TURN = np.diag([-1.0, -1.0, 1.0])


class PilotError(RuntimeError):
    """The simulated motion did not satisfy a pickup or placement check."""


@dataclass(frozen=True)
class PickPlan:
    name: str
    source_pose: np.ndarray
    approach: list
    carry: list
    retreat: list
    drop: DropTarget
    report: dict


def _interpolate_rotation(start, end, fraction):
    first, last = np.empty(4), np.empty(4)
    mujoco.mju_mat2Quat(first, start.ravel())
    mujoco.mju_mat2Quat(last, end.ravel())
    alignment = float(first @ last)
    if alignment < 0.0:
        last = -last
    angle = math.acos(min(1.0, abs(alignment)))
    if angle < 1e-4:
        quat = (1.0 - fraction) * first + fraction * last
    else:
        quat = math.sin((1.0 - fraction) * angle) * first + math.sin(fraction * angle) * last
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat / np.linalg.norm(quat))
    return rotation.reshape(3, 3)


def _alternate_ik_seeds(model, scratch, q):
    """Move the IK seed along the redundant direction at the current TCP pose."""
    scratch.qpos[:7] = q
    mujoco.mj_forward(model, scratch)
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, model.site("tcp").id)
    jacobian = np.vstack((jac_pos[:, :7], jac_rot[:, :7]))
    direction = np.linalg.svd(jacobian)[2][-1]
    q_min, q_max = model.jnt_range[:7].T
    return [np.clip(q + step * direction, q_min, q_max) for step in (0.20, -0.20, 0.38, -0.38)]


def plan_pick(kinematics, model, data, drop: DropTarget, start_q, spec, previous, scratch) -> PickPlan:
    """Solve a continuous empty and loaded transfer for the selected placement."""
    name = drop.name
    grasp, grasp_rot = tool_target(data.site(f"{name}_grasp"))
    release, release_rot = drop.release_xyz, drop.rotation
    slide = spec["grasp"]["approach_slide_m"]
    release_slide = spec["release"].get("open_slide_m", OPEN_SLIDE_M)
    seed = np.asarray(start_q)

    def solve(position, rotation, guess):
        return kinematics.ik(
            position, rotation, guess, max_iter=320, damping=0.055, tol_pos=0.00018, tol_rot=0.0006,
        )

    def waypoint(phase, position, rotation, opening, duration):
        nonlocal seed
        q, solved = solve(position, rotation, seed)
        solved = solved and np.max(np.abs(q - seed)) <= 0.40
        if not solved:
            for alternate in _alternate_ik_seeds(model, scratch, seed):
                q, solved = solve(position, rotation, alternate)
                if solved and np.max(np.abs(q - seed)) <= 0.40:
                    break
            else:
                solved = False
        if solved:
            seed = np.asarray(q)
            return phase, np.r_[seed, opening], duration
        raise PilotError(f"{name} IK failed in {phase} at {np.round(position, 4).tolist()}")

    def curve(phases, start, start_rot, end, end_rot, start_z, end_z, jaw_openings, rises):
        nonlocal seed
        initial_q = seed
        rotation_biases = (0.0, 0.80, -0.80) if phases[1] == "transit" else (0.0,)
        for bias in rotation_biases:
            for rise_m in rises:
                seed = initial_q
                points, progress = transfer_samples(start, end, start_z, end_z, rise_m, 15)
                lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
                knots = []
                try:
                    for position, amount, length in zip(points[1:], progress[1:], lengths, strict=True):
                        phase = phases[0] if amount < 0.025 else phases[2] if amount > 0.985 else phases[1]
                        angle_progress = amount + bias * amount * (1.0 - amount)
                        rotation = _interpolate_rotation(start_rot, end_rot, angle_progress)
                        opening = (1.0 - amount) * jaw_openings[0] + amount * jaw_openings[1]
                        knots.append(waypoint(phase, position, rotation, opening, max(0.07, length / 0.24)))
                except PilotError as error:
                    failure = error
                    continue
                return knots, {
                    "start_m": start.tolist(), "end_m": end.tolist(), "rise_m": rise_m,
                    "reference_length_m": float(lengths.sum()), "rotation_bias": bias,
                }
        raise PilotError(f"{name} has no reachable {phases[1]} curve. {failure}")

    hover_z = grasp[2] + HOVER_HEIGHT_M[name]
    if previous is None:
        tcp = data.site("tcp")
        start_xyz, start_rot = tcp.xpos.copy(), tcp.xmat.reshape(3, 3).copy()
        start_z, start_slide = start_xyz[2], data.qpos[7]
        distance_origin, entry_phase, transit_rises = start_xyz, "hover", (0.0,)
    else:
        start = previous.drop
        start_xyz, start_rot = start.release_xyz, start.rotation
        start_z, start_slide = start.exit_z, previous.retreat[-1][1][7]
        distance_origin, entry_phase = start_xyz, "extract"
        transit_rises = (EMPTY_RISE_M, 0.004, 0.0)

    for flipped in (False, True):
        # Both jaw assignments pinch the same rim section and keep the payload pose.
        pickup_rot = grasp_rot @ WRIST_HALF_TURN if flipped else grasp_rot
        drop_rot = release_rot @ WRIST_HALF_TURN if flipped else release_rot
        seed = np.asarray(start_q)
        try:
            approach, transit_report = curve(
                (entry_phase, "transit", "descend"), start_xyz, start_rot, grasp, pickup_rot,
                start_z, hover_z, (start_slide, slide), transit_rises,
            )
            carry, carry_report = curve(
                ("lift", "carry", "lower"), grasp, pickup_rot, release, drop_rot,
                grasp[2] + lift_height_m(grasp, name), drop.carry_z, (CLOSED_SLIDE_M, CLOSED_SLIDE_M),
                (CARRY_RISE_M, 0.008, 0.002, 0.028),
            )
            retreat = [waypoint("extract", drop.exit_xyz, drop_rot, release_slide, 0.38)]
        except PilotError as error:
            failure = error
            continue
        break
    else:
        raise failure
    report = {
        "object": name, "grasp_tcp_m": grasp.tolist(), "release_tcp_m": release.tolist(),
        "basket_xy_m": drop.center.tolist(), "resting_xy_estimate_m": drop.resting_center.tolist(),
        "nearest_from_tcp_m": distance_origin.tolist(),
        "grasp_distance_m": float(np.linalg.norm(grasp - distance_origin)),
        "carry_curve": carry_report, "approach_curve": transit_report, "wrist_flipped": flipped,
    }
    return PickPlan(name, data.joint(f"{name}_free").qpos.copy(), approach, carry, retreat,
                    replace(drop, rotation=drop_rot) if flipped else drop, report)


class BusTablePilot:
    """Run retimed reference positions with simulated pad-contact gates."""

    def __init__(self, model, data, config, kinematics, observe):
        self.model, self.data = model, data
        self.config, self.kinematics, self.observe = config, kinematics, observe
        self.rate_hz = round(1.0 / model.opt.timestep)
        self.command = np.r_[config["robot"]["home_q_rad"], config["robot"]["gripper_opening_m"]]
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
        self.route_search = {}

    def _step(self, command, phase, target_body=None, allow_pad_contact=False):
        model, data = self.model, self.data
        desired_velocity = (command[:7] - self.command[:7]) * self.rate_hz
        self.command = command
        # Capture the observation before advancing the state, so each recorded
        # row pairs the current state with the command that will act on it.
        self.observe(phase, None if phase == "extract" else target_body, data, command, self.forces)
        data.ctrl[:7] = np.clip(
            data.qfrc_bias[:7] + ARM_KP * (command[:7] - data.qpos[:7])
            + ARM_KD * (desired_velocity - data.qvel[:7]), -60, 60,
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
                if phase == "carry" and target_body in (model.geom_bodyid[first], model.geom_bodyid[second]):
                    mujoco.mj_contactForce(model, data, index, self.contact_force)
                    if self.contact_force[0] >= 0.10:
                        names = (self.geom_names[first], self.geom_names[second])
                        raise PilotError(f"carried object contact {names} at {data.time:.3f} s")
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

    def _follow(self, waypoints, target_body=None, allow_pad_contact=False):
        phases, knots, times = zip(*waypoints, strict=True)
        knots = np.vstack((self.command, knots))
        try:
            actions, counts = sample_joint_path(knots, times, self.rate_hz, MAX_SPEED, MAX_ACCEL)
        except RuntimeError:
            try:
                actions, counts = sample_joint_path(
                    knots, np.asarray(times) * 1.6, self.rate_hz, MAX_SPEED, MAX_ACCEL,
                )
            except RuntimeError as error:
                raise PilotError(f"could not retime the path into {phases[-1]}") from error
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

    def plan_episode(self, names, sizes_m) -> list[PickPlan]:
        grasps = {name: tool_target(self.data.site(f"{name}_grasp"))[0] for name in names}
        candidates = basket_candidates(self.model, self.data, self.config, sizes_m, names)
        ranked = rank_routes(self.data.site("tcp").xpos.copy(), grasps, candidates)
        self.route_search = {"geometry_valid_routes": len(ranked), "ik_prefixes_checked": 0,
                             "physics_routes_checked": 0}
        if not ranked:
            raise PilotError("no compatible basket placement combination")
        scratch = mujoco.MjData(self.model)
        preview_data = mujoco.MjData(self.model)
        cache = {}
        failed_prefix = set()
        failure = ""
        for rank, (cost, route) in enumerate(ranked, start=1):
            plan = []
            prefix = ()
            for drop in route:
                prefix = (*prefix, drop.index)
                if prefix in failed_prefix:
                    break
                if prefix not in cache:
                    if self.route_search["ik_prefixes_checked"] >= 48:
                        raise PilotError(f"route IK search limit reached. Last failure: {failure}")
                    self.route_search["ik_prefixes_checked"] += 1
                    previous = plan[-1] if plan else None
                    start_q = previous.carry[-1][1][:7] if previous else self.command[:7]
                    try:
                        cache[prefix] = plan_pick(self.kinematics, self.model, self.data, drop, start_q,
                                                  self.config["objects"][drop.name], previous, scratch)
                    except PilotError as error:
                        failure = str(error)
                        failed_prefix.add(prefix)
                        break
                plan.append(cache[prefix])
            if len(plan) == len(names):
                self.route_search["physics_routes_checked"] += 1
                mujoco.mj_copyData(preview_data, self.model, self.data)
                preview = BusTablePilot(self.model, preview_data, self.config, self.kinematics, lambda *_: None)
                preview.command = self.command.copy()
                verified_distances = []
                prefix = ()
                try:
                    remaining = list(names)
                    for pick in plan:
                        prefix = (*prefix, pick.drop.index)
                        tcp = preview_data.site("tcp").xpos.copy()
                        distances = {name: float(np.linalg.norm(grasps[name] - tcp)) for name in remaining}
                        if pick.name != min(distances, key=lambda name: (distances[name], name)):
                            raise PilotError(f"{pick.name} is not nearest from the simulated TCP")
                        verified_distances.append((tcp.tolist(), distances))
                        preview.pick(pick)
                        remaining.remove(pick.name)
                    preview.finish(plan, timeout_s=1.8)
                except PilotError as error:
                    failure = str(error)
                    failed_prefix.add(prefix)
                    if self.route_search["physics_routes_checked"] >= 12:
                        raise PilotError(f"route physics search limit reached. Last failure: {failure}") from error
                    continue
                for pick, (tcp, distances) in zip(plan, verified_distances, strict=True):
                    pick.report.update(verified_nearest_from_tcp_m=tcp, verified_grasp_distances_m=distances)
                self.route_search.update(selected_rank=rank, ranked_distance_m=cost)
                return plan
        raise PilotError(f"basket placement combinations failed validation. Last failure: {failure}")

    def pick(self, plan: PickPlan):
        name = plan.name
        body_id = self.model.body(name).id
        spec = self.config["objects"][name]
        pose = self.data.joint(f"{name}_free").qpos
        if (np.linalg.norm(pose[:3] - plan.source_pose[:3]) > 0.003
                or abs(pose[3:] @ plan.source_pose[3:]) < math.cos(math.radians(1.5))):
            raise PilotError(f"{name} moved from its planned pickup pose")
        self._follow(plan.approach, body_id)
        self._follow([("close", np.r_[self.command[:7], CLOSED_SLIDE_M], 0.35)], body_id, True)
        self._wait_for_gate("close", body_id, loaded=True)
        grasp = spec["grasp"]
        rim = self._rim_grasp(name, body_id, grasp) if "rim" in grasp else None
        self.events.append({
            "object": name, "phase": "grasped", "time_s": self.data.time,
            "forces_n": self.forces.tolist(), "contacts": self.contact_points.copy(),
            "rim_grasp": rim,
        })
        self._follow(plan.carry, body_id, True)
        # Thin contacts can alternate across solver steps as the arm decelerates.
        for _ in range(math.ceil(0.030 * self.rate_hz)):
            if np.all(self.forces > 0):
                break
            self._step(self.command, "lower", body_id, True)
        if not np.all(self.forces > 0):
            raise PilotError(f"{name} lost pad contact on the way to the basket")
        release_slide = spec["release"].get("open_slide_m", OPEN_SLIDE_M)
        self._follow([("open", np.r_[self.command[:7], release_slide], 0.44)], body_id, True)
        self._wait_for_gate("open", body_id, loaded=False)
        self.events.append({"object": name, "phase": "released", "time_s": self.data.time})

    def finish(self, plan: list[PickPlan], timeout_s: float):
        self._follow(plan[-1].retreat)
        self.settle([pick.name for pick in plan], timeout_s)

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
