"""Geometry for continuous bus-table transfers and basket placement search."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from ..simulation.bus_table import footprint_half_extents, footprints_separated, rotate_xy


PAD_OFFSET_M = 0.096735
PAD_HALF_HEIGHT_M = 0.015794
OPEN_SLIDE_M = 0.001
HOVER_HEIGHT_M = {"plate": 0.030, "spoon": 0.033, "bowl": 0.040, "mug": 0.041}
CARRY_RISE_M = 0.017
EMPTY_RISE_M = 0.009
BASKET_ITEM_GAP_M = 0.004
# Measured settling offsets from the held pose along the selected rim radius.
RIM_SETTLING_SHIFT_M = {"plate": 0.010, "bowl": 0.016, "mug": 0.014}


@dataclass(frozen=True)
class DropTarget:
    index: int
    name: str
    center: np.ndarray
    half: np.ndarray
    resting_center: np.ndarray
    pad_center: np.ndarray
    pad_half: np.ndarray
    pad_tip_z: float
    resting_top_z: float
    release_xyz: np.ndarray
    rotation: np.ndarray
    carry_z: float
    exit_z: float

    @property
    def exit_xyz(self) -> np.ndarray:
        return np.r_[self.release_xyz[:2], self.exit_z]


def _smootherstep(fraction):
    t = np.clip(fraction, 0.0, 1.0)
    return t**3 * (10.0 - t * (15.0 - 6.0 * t))


def transfer_curve(start, end, clear_start_z, clear_end_z, rise_m, fractions):
    """Return a C2 Cartesian path with vertical entry and exit at the endpoints."""
    t = np.asarray(fractions)
    progress = _smootherstep((t - 0.14) / 0.72)
    points = np.asarray(start) + progress[..., None] * (np.asarray(end) - start)
    above = (1.0 - progress) * clear_start_z + progress * clear_end_z
    above += 4.0 * rise_m * progress * (1.0 - progress)
    takeoff = (clear_start_z - start[2]) * (1.0 - _smootherstep(t / 0.34))
    descent = (clear_end_z - end[2]) * _smootherstep((t - 0.66) / 0.34)
    points[..., 2] = above - takeoff - descent
    return points, progress


def transfer_samples(start, end, clear_start_z, clear_end_z, rise_m, count):
    """Sample the curve at equal distances to avoid dense knots around the ends."""
    fractions = np.linspace(0.0, 1.0, 129)
    points, _ = transfer_curve(start, end, clear_start_z, clear_end_z, rise_m, fractions)
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    uniform = np.interp(np.linspace(0.0, lengths[-1], count + 1), lengths, fractions)
    return transfer_curve(start, end, clear_start_z, clear_end_z, rise_m, uniform)


def tool_target(site) -> tuple[np.ndarray, np.ndarray]:
    rotation = site.xmat.reshape(3, 3).copy()
    return site.xpos - PAD_OFFSET_M * rotation[:, 2], rotation


def lift_height_m(grasp_xyz, name) -> float:
    # Items that start close to the near basket wall must rise earlier.
    extra = 0.022 if name == "bowl" else 0.0
    return extra + float(np.interp(grasp_xyz[1], [-0.20, -0.045], [0.040, 0.066]))


def basket_candidates(model, data, config, sizes_m, names) -> dict[str, list[DropTarget]]:
    basket = data.body("basket")
    rotation = basket.xmat.reshape(3, 3)
    wall_x, wall_y = model.geom("basket_wall_xp"), model.geom("basket_wall_yp")
    inner = np.array([wall_x.pos[0] - wall_x.size[0], wall_y.pos[1] - wall_y.size[1]])
    rim_z = data.geom("basket_wall_xp").xpos[2] + wall_x.size[2]
    floor_z = model.geom("basket_floor").size[2] * 2
    candidates = {}
    index = 0
    for name in names:
        spec = config["objects"][name]
        release, grasp = spec["release"], spec["grasp"]
        yaw = release["yaw_deg"]
        nominal_xy = np.asarray(release["pos_xy"])
        nominal_tcp, tool_rotation = tool_target(data.site(f"{name}_release"))
        half = footprint_half_extents(sizes_m[name], yaw, spec.get("round_footprint", False))
        opening = release.get("open_slide_m", OPEN_SLIDE_M)
        pad_offset = rotate_xy(yaw) @ grasp["pad_center_m"][:2]
        pad_half = np.abs(rotate_xy(yaw + grasp["yaw_deg"])) @ [0.0119595, 0.057 - opening]
        settle_shift = np.zeros(2)
        if "rim" in grasp:
            rim_vector = pad_offset - rotate_xy(yaw) @ grasp["rim"]["center_xy_m"]
            settle_shift = RIM_SETTLING_SHIFT_M[name] * rim_vector / np.linalg.norm(rim_vector)
        lo = np.maximum(-inner + half + 0.004, -inner + pad_half + 0.003 - pad_offset)
        hi = np.minimum(inner - half - 0.004, inner - pad_half - 0.003 - pad_offset)
        lo = np.maximum(lo, -inner + half + 0.004 - settle_shift)
        hi = np.minimum(hi, inner - half - 0.004 - settle_shift)
        candidates[name] = []
        if np.any(lo > hi):
            continue
        grid = list(product(np.linspace(lo[0], hi[0], 5), np.linspace(lo[1], hi[1], 5)))
        if np.all(nominal_xy >= lo) and np.all(nominal_xy <= hi):
            grid.append(tuple(nominal_xy))
        for center in grid:
            center = np.asarray(center)
            tcp = nominal_tcp + rotation @ [*(center - nominal_xy), 0.0]
            tilt_clearance = 0.029 if name == "bowl" else 0.006
            carry_z = max(tcp[2] + 0.010, rim_z + config["basket"]["release_clearance_m"]
                          + grasp["pad_center_m"][2] + PAD_OFFSET_M + tilt_clearance)
            exit_z = max(tcp[2] + 0.030, rim_z + PAD_OFFSET_M + 0.025)
            candidates[name].append(DropTarget(
                index, name, center, half, center + settle_shift, center + pad_offset, pad_half,
                tcp[2] - basket.xpos[2] - PAD_OFFSET_M - PAD_HALF_HEIGHT_M,
                floor_z + sizes_m[name][2], tcp, tool_rotation, carry_z, exit_z,
            ))
            index += 1
    return candidates


def _path_length(start, end, start_z, end_z, rise_m):
    path, _ = transfer_curve(start, end, start_z, end_z, rise_m, np.linspace(0, 1, 33))
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def rank_routes(start_xyz, grasps, candidates):
    """Rank complete compatible placements by reference TCP travel distance."""
    placements = {drop.index: drop for options in candidates.values() for drop in options}

    @lru_cache(maxsize=None)
    def compatible(previous_index, new_index):
        previous, new = placements[previous_index], placements[new_index]
        previous_box = (previous.resting_center, previous.half)
        footprint = ((new.center + new.resting_center) / 2.0,
                     new.half + np.abs(new.resting_center - new.center) / 2.0)
        if not footprints_separated([previous_box, footprint], BASKET_ITEM_GAP_M):
            return False
        return (new.pad_tip_z >= previous.resting_top_z + 0.003
                or footprints_separated([previous_box, (new.pad_center, new.pad_half)], 0.004))

    @lru_cache(maxsize=None)
    def approach(previous_index, name):
        end = grasps[name]
        hover = end[2] + HOVER_HEIGHT_M[name]
        if previous_index is None:
            return _path_length(start_xyz, end, start_xyz[2], hover, 0.0)
        previous = placements[previous_index]
        return _path_length(previous.release_xyz, end, previous.exit_z, hover, EMPTY_RISE_M)

    carry_lengths = {
        index: _path_length(grasps[drop.name], drop.release_xyz,
                            grasps[drop.name][2] + lift_height_m(grasps[drop.name], drop.name),
                            drop.carry_z, CARRY_RISE_M)
        for index, drop in placements.items()
    }
    ranked = []

    def visit(prefix, remaining, cost):
        previous = placements[prefix[-1]] if prefix else None
        if not remaining:
            ranked.append((cost + previous.exit_z - previous.release_xyz[2], prefix))
            return
        current = previous.release_xyz if previous else start_xyz
        name = min(remaining, key=lambda item: (np.linalg.norm(grasps[item] - current), item))
        approach_cost = approach(previous.index if previous else None, name)
        left = tuple(item for item in remaining if item != name)
        for drop in candidates[name]:
            if all(compatible(occupied, drop.index) for occupied in prefix):
                visit((*prefix, drop.index), left, cost + approach_cost + carry_lengths[drop.index])

    visit((), tuple(grasps), 0.0)
    return [(cost, tuple(placements[index] for index in route)) for cost, route in sorted(ranked)]
