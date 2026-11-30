import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from occlusion_masking.control.bus_table_route import DropTarget, rank_routes, transfer_curve
from occlusion_masking.simulation.bus_table import (
    build_scene_xml,
    footprint_half_extents,
    oriented_footprints_separated,
    reset_scene,
    rotate_xy,
    sample_layout,
)
from occlusion_masking.simulation.visibility import COLLISION_GROUP


CONFIG = Path(__file__).resolve().parents[1] / "configs/bus_table_scene.json"
# Mesh bounds from the SimReady manifests, rounded to the nearest micrometre.
ASSET_SIZES_M = {
    "plate": (0.254398, 0.178178, 0.108397),
    "bowl": (0.152310, 0.152326, 0.073979),
    "mug": (0.096881, 0.144512, 0.121900),
    "spoon": (0.282193, 0.072026, 0.027999),
    "basket": (0.414504, 0.323403, 0.149373),
}


@pytest.fixture
def config():
    return json.loads(CONFIG.read_text())


@pytest.fixture
def sizes(config):
    return {
        name: np.multiply(size, config["objects"].get(name, config["basket"])["scale_xyz"])
        for name, size in ASSET_SIZES_M.items()
    }


def test_seeded_layouts_stay_separated_and_on_their_side(config, sizes):
    table = config["table"]
    basket = config["basket"]
    edge = config["spawn"]["table_edge_margin_m"]
    gap = config["spawn"]["min_gap_m"]
    center_bounds = np.asarray(config["spawn"]["center_bounds_xy_m"])
    occupied_quadrants = {name: set() for name in config["objects"]}
    layouts = []
    for seed in range(128):
        layout = sample_layout(config, sizes, seed)
        assert layout == sample_layout(config, sizes, seed)
        layouts.append(tuple(layout.items()))
        bounds = []
        for name, pose in layout.items():
            spec = config["objects"][name]
            center = np.array(pose.pos_xy_m)
            is_round = spec.get("round_footprint", False)
            half = footprint_half_extents(sizes[name], pose.yaw_deg, is_round)
            assert np.all(center >= center_bounds[:, 0]) and np.all(center <= center_bounds[:, 1])
            occupied_quadrants[name].add(tuple(center > center_bounds.mean(axis=1)))
            assert abs(pose.yaw_deg - spec["yaw_deg"]) <= spec["yaw_jitter_deg"]
            assert np.all(np.abs(center - table["center_xy"]) + half + edge <= table["half_size_xy"])
            assert (basket["pos_xy"][1] - sizes["basket"][1] / 2) - (center[1] + half[1]) >= gap
            assert center[1] + half[1] <= config["spawn"]["divide_y_m"]
            bounds.append((center, rotate_xy(pose.yaw_deg), sizes[name][:2] / 2, is_round))
        for first, second in combinations(bounds, 2):
            assert oriented_footprints_separated(first, second, gap)
    assert len(set(layouts)) == len(layouts)
    assert all(len(quadrants) == 4 for quadrants in occupied_quadrants.values())


def test_impossible_layout_fails_after_bounded_attempts(config, sizes):
    config["spawn"]["max_attempts"] = 2
    config["spawn"]["center_bounds_xy_m"] = [[0.30, 0.31], [-0.15, -0.14]]
    with pytest.raises(ValueError, match="no valid bus-table layout for seed 13 in 2 attempts"):
        sample_layout(config, sizes, 13)


def test_transfer_curve_blends_vertical_pickup_and_placement():
    start = np.array([0.352, -0.208, 0.33])
    end = np.array([0.264, 0.151, 0.37])
    clear_start, clear_end, rise_m = 0.390, 0.410, 0.026
    points, progress = transfer_curve(start, end, clear_start, clear_end, rise_m, [0, 0.1, 0.5, 0.9, 1])
    np.testing.assert_allclose(points[[0, -1]], [start, end])
    np.testing.assert_allclose(points[[1, 3], :2], [start[:2], end[:2]])
    assert points[1, 2] > start[2] and points[3, 2] > end[2]
    assert points[2, 2] == pytest.approx((clear_start + clear_end) / 2 + rise_m)
    assert progress[2] == pytest.approx(0.5)

    step = 1e-5
    for join in (0.14, 0.34, 0.66, 0.86):
        p, _ = transfer_curve(start, end, clear_start, clear_end, rise_m, join + step * np.arange(-2, 3))
        left_velocity = (3 * p[2] - 4 * p[1] + p[0]) / (2 * step)
        right_velocity = (-3 * p[2] + 4 * p[3] - p[4]) / (2 * step)
        np.testing.assert_allclose(left_velocity, right_velocity, atol=1e-7)
        left_acceleration = (p[2] - 2 * p[1] + p[0]) / step**2
        right_acceleration = (p[4] - 2 * p[3] + p[2]) / step**2
        np.testing.assert_allclose(left_acceleration, right_acceleration, atol=0.015)


def test_route_considers_later_drops_before_choosing_first_slot():
    def drop(index, name, x):
        center = np.array([x, 0.16])
        half = np.array([0.04, 0.04])
        return DropTarget(index, name, center, half, center, center, half, 0.05, 0.04,
                          np.r_[center, 0.32], np.eye(3), 0.39, 0.40)

    grasps = {"bowl": np.array([0, -0.02, 0.28]), "mug": np.array([0.09, -0.05, 0.30])}
    candidates = {"bowl": [drop(0, "bowl", 0.02), drop(1, "bowl", 0.13)],
                  "mug": [drop(2, "mug", 0.02), drop(3, "mug", 0.50)]}
    start = np.array([0, -0.025, 0.3])
    ranked = rank_routes(start, grasps, candidates)
    costs = {tuple(target.index for target in route): cost for cost, route in ranked}
    assert tuple(target.index for target in ranked[0][1]) == (1, 2)
    assert costs[1, 2] < costs[0, 3]
    assert (0, 2) not in costs


def test_compiled_scene_reset_clears_state_and_provides_contact_surfaces(config, tmp_path):
    for name, (width, length, height) in ASSET_SIZES_M.items():
        folder = tmp_path / name
        (folder / "collision").mkdir(parents=True)
        obj = (
            f"v {-width / 2} {-length / 2} 0\nv {width / 2} {-length / 2} 0\n"
            f"v 0 {length / 2} 0\nv 0 0 {height}\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
        )
        (folder / "visual.obj").write_text(obj)
        (folder / "collision/hull.obj").write_text(obj)
        collision = None
        if name in ("plate", "bowl"):
            parts = []
            for index, offset in enumerate((-0.04, 0.04)):
                part = f"collision/{index:02d}.obj"
                (folder / part).write_text(
                    f"v {offset - 0.02} -0.02 0\nv {offset + 0.02} -0.02 0\n"
                    f"v {offset} 0.02 0\nv {offset} 0 0.04\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
                )
                parts.append({"file": part})
            collision = {"parts": parts}
        (folder / "manifest.json").write_text(json.dumps({
            "size": [width, length, height],
            "visual": [{"file": "visual.obj"}],
            "collision": collision,
        }))
    robot = tmp_path / "robot.xml"
    joint_names = [f"joint{i}" for i in range(1, 8)] + [
        f"grip_gripper_slide_joint_{side}" for side in ("right", "left")
    ]
    bodies = "".join(
        f'<body pos="-{i + 1} 0 0"><joint name="{joint}" />'
        '<geom type="sphere" size="0.01" /></body>'
        for i, joint in enumerate(joint_names)
    )
    # The scene mounts the wrist camera on the gripper base body.
    bodies += '<body name="grip_base_link" pos="0 0 0"><geom type="sphere" size="0.01" /></body>'
    robot.write_text(
        '<mujoco><default><geom contype="0" conaffinity="0" /></default>'
        f'<asset></asset><worldbody>{bodies}</worldbody></mujoco>'
    )
    xml, assets = build_scene_xml(config, tmp_path, robot, seed=13)
    model = mujoco.MjModel.from_xml_string(xml)
    for name, camera in config["cameras"].items():
        expected = "grip_base_link" if camera.get("mount") == "gripper" else "world"
        assert model.body(model.camera(name).bodyid[0]).name == expected
    data = mujoco.MjData(model)
    layout = assets["layout"]
    reset_scene(model, data, config, layout)
    initial = data.qpos.copy()
    for name, pose in layout.items():
        assert data.body(name).xpos == pytest.approx((*pose.pos_xy_m, config["table"]["top_z"]))
        assert data.body(name).xquat[1:3] == pytest.approx([0, 0])
        assert data.site(f"{name}_grasp").xmat[-1] == pytest.approx(-1)
        spec = config["objects"][name]
        default_drop = assets["sizes_m"]["basket"][2] + config["basket"]["release_clearance_m"]
        drop = spec["release"].get("bottom_z_m", default_drop)
        assert model.site(f"{name}_release").pos[2] == pytest.approx(drop + spec["grasp"]["pad_center_m"][2])
    assert model.body("basket").jntnum[0] == 0
    for name in ("table", "basket_floor", "basket_wall_xp", "plate_col_00", "plate_col_01",
                 "bowl_col_00", "mug_wall_00", "mug_floor", "spoon_col"):
        assert model.geom(name).contype[0] == model.geom(name).conaffinity[0] == 1
    for name in ("plate", "bowl", "mug"):
        grasp = config["objects"][name]["grasp"]
        assert model.site(f"{name}_grasp").pos == pytest.approx(grasp["pad_center_m"])
    mug = data.body("mug")
    mouth_xy = config["objects"]["mug"]["grasp"]["rim"]["center_xy_m"]
    ray_start = mug.xpos + mug.xmat.reshape(3, 3) @ [*mouth_xy, assets["sizes_m"]["mug"][2] + 0.01]
    groups = np.zeros(6, dtype=np.uint8)
    groups[COLLISION_GROUP] = 1
    hit = np.zeros(1, dtype=np.int32)
    distance = mujoco.mj_ray(model, data, ray_start, np.array([0.0, 0.0, -1.0]), groups, 1, -1, hit)
    assert hit[0] == model.geom("mug_floor").id
    assert distance == pytest.approx(assets["sizes_m"]["mug"][2] + 0.01 - config["objects"]["mug"]["cup_shell"]["bottom_m"])
    assert model.geom("mug_vis_0").contype[0] == 0
    data.time = 1.0
    data.qvel[:] = 0.1
    reset_scene(model, data, config, sample_layout(config, assets["sizes_m"], 41))
    assert not np.array_equal(data.qpos, initial)
    reset_scene(model, data, config, layout)
    np.testing.assert_array_equal(data.qpos, initial)
    assert not np.any(data.qvel)
    assert data.time == 0
