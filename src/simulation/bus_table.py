"""Build and reset the MuJoCo single-arm bus-table scene."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np

from shared._paths import ROOT
from .visibility import COLLISION_GROUP, REFERENCE_GEOM, REFERENCE_GROUP, REFERENCE_SITE

CONTACT = (
    f'contype="1" conaffinity="1" group="{COLLISION_GROUP}" '
    'friction="0.9 0.02 0.0001" solref="0.004 1"'
)
BUS_TABLE_EXAMPLE_SEED = 219


@dataclass(frozen=True)
class SpawnPose:
    pos_xy_m: tuple[float, float]
    yaw_deg: float


def quat_yaw(degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def rotate_xy(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def footprint_half_extents(size, yaw_deg: float, round_footprint: bool = False) -> np.ndarray:
    half = np.asarray(size[:2]) / 2.0
    if round_footprint:
        # The round meshes can be slightly asymmetric around the centered origin.
        return np.full(2, 1.005 * half.max())
    return np.abs(rotate_xy(yaw_deg)) @ half


def footprints_separated(boxes: list[tuple[np.ndarray, np.ndarray]], gap_m: float) -> bool:
    return all(
        np.any(np.abs(center_a - center_b) - half_a - half_b >= gap_m)
        for (center_a, half_a), (center_b, half_b) in combinations(boxes, 2)
    )


def oriented_footprints_separated(first, second, gap_m: float) -> bool:
    """Check a sufficient projected clearance on the footprints' planar axes."""
    center_a, axes_a, half_a, round_a = first
    center_b, axes_b, half_b, round_b = second
    delta = center_a - center_b
    distance = np.linalg.norm(delta)
    if distance <= gap_m:
        return False
    axes = np.column_stack((axes_a, axes_b, delta / distance))
    support_a = 1.005 * half_a.max() if round_a else half_a @ np.abs(axes_a.T @ axes)
    support_b = 1.005 * half_b.max() if round_b else half_b @ np.abs(axes_b.T @ axes)
    return bool(np.any(np.abs(delta @ axes) - support_a - support_b >= gap_m))


def sample_layout(config: dict, sizes_m: dict, seed: int) -> dict[str, SpawnPose]:
    """Sample a complete, upright layout using scaled asset sizes and a per-episode seed."""
    objects = config["objects"]
    nominal = {
        name: SpawnPose(tuple(spec["pos_xy"]), float(spec["yaw_deg"]))
        for name, spec in objects.items()
    }
    if "spawn" not in config:
        return nominal

    spawn = config["spawn"]
    gap = float(spawn["min_gap_m"])
    edge = float(spawn["table_edge_margin_m"])
    divide_y = float(spawn["divide_y_m"])
    max_attempts = int(spawn["max_attempts"])
    if not np.isfinite([gap, edge, divide_y]).all() or min(gap, edge) < 0 or max_attempts < 1:
        raise ValueError("invalid bus-table spawn margins or attempt limit")
    table = config["table"]
    table_center = np.asarray(table["center_xy"])
    table_half = np.asarray(table["half_size_xy"])
    table_lo, table_hi = table_center - table_half + edge, table_center + table_half - edge
    basket = config["basket"]
    basket_center = np.asarray(basket["pos_xy"])
    basket_half = footprint_half_extents(sizes_m["basket"], basket["yaw_deg"])
    if (np.any(basket_center - basket_half < table_lo)
            or np.any(basket_center + basket_half > table_hi)
            or basket_center[1] - basket_half[1] < divide_y + gap):
        raise ValueError("basket footprint must fit on the table beyond the spawn divide and gap")

    source_hi = table_hi.copy()
    source_hi[1] = min(source_hi[1], divide_y)
    rng = np.random.default_rng(seed)
    common_bounds = spawn.get("center_bounds_xy_m")
    if common_bounds is not None:
        common_bounds = np.asarray(common_bounds, dtype=float)
        if (common_bounds.shape != (2, 2) or not np.isfinite(common_bounds).all()
                or np.any(common_bounds[:, 0] >= common_bounds[:, 1])):
            raise ValueError("invalid shared bus-table spawn bounds")
    bounds = {}
    names = sorted(objects)
    for name in names:
        spec = objects[name]
        yaw_jitter = float(spec["yaw_jitter_deg"])
        if not np.isfinite(yaw_jitter) or yaw_jitter < 0:
            raise ValueError(f"invalid bus-table spawn jitter for {name}")
        pos = nominal[name]
        if common_bounds is None:
            spread = np.asarray(spec["xy_jitter_m"], dtype=float)
            if not np.isfinite(spread).all() or np.any(spread < 0):
                raise ValueError(f"invalid bus-table spawn jitter for {name}")
            xy_bounds = np.asarray(pos.pos_xy_m)[:, None] + spread[:, None] * [-1, 1]
        else:
            xy_bounds = common_bounds
        bounds[name] = np.vstack((xy_bounds, [pos.yaw_deg - yaw_jitter, pos.yaw_deg + yaw_jitter]))

    draws_per_item = 1
    if common_bounds is not None:
        names.sort(key=lambda name: (-sizes_m[name][0] * sizes_m[name][1], name))
        draws_per_item = 32
    for _ in range(max_attempts):
        poses = {}
        boxes = []
        for name in names:
            is_round = objects[name].get("round_footprint", False)
            for _ in range(draws_per_item):
                center_x, center_y, yaw = rng.uniform(bounds[name][:, 0], bounds[name][:, 1])
                center = np.array([center_x, center_y])
                half = footprint_half_extents(sizes_m[name], yaw, is_round)
                if np.any(center - half < table_lo) or np.any(center + half > source_hi):
                    continue
                if common_bounds is not None:
                    box = (center, rotate_xy(yaw), np.asarray(sizes_m[name][:2]) / 2, is_round)
                    if not all(oriented_footprints_separated(box, other, gap) for other in boxes):
                        continue
                else:
                    box = (center, half)
                    if not footprints_separated([*boxes, box], gap):
                        continue
                boxes.append(box)
                poses[name] = SpawnPose(tuple(center.tolist()), float(yaw))
                break
            else:
                break
        if len(poses) == len(objects):
            return poses
    raise ValueError(f"no valid bus-table layout for seed {seed} in {max_attempts} attempts")


def lookat_quat(position, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    position = np.asarray(position, dtype=float)
    target = np.asarray(target, dtype=float)
    forward = target - position
    forward /= np.linalg.norm(forward)
    z = -forward
    up = np.asarray(up, dtype=float)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-8:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    matrix = np.column_stack([x, y, z])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, matrix.reshape(9))
    return quat


def assign_xml_group(xml: str, tag: str, name: str, group: int) -> str:
    """Put one named element into a visibility group in an MJCF string."""
    pattern = re.compile(rf'(<{tag}\b(?=[^>]*\bname="{re.escape(name)}")[^>]*?)(\s*/?>)')

    def replace(match: re.Match[str]) -> str:
        head = re.sub(r'\s+group="[^"]*"', "", match.group(1))
        return f'{head} group="{group}"{match.group(2)}'

    return pattern.sub(replace, xml, count=1)


def insert_body_child(xml: str, body_name: str, child_xml: str) -> str:
    """Add one MJCF child element to the first body with this exact name."""
    pattern = re.compile(rf'(<body\b(?=[^>]*\bname="{re.escape(body_name)}")[^>]*>)')
    if not pattern.search(xml):
        raise ValueError(f"robot MJCF lacks the body {body_name} for a mounted camera")
    return pattern.sub(lambda match: f"{match.group(1)}\n    {child_xml}", xml, count=1)


def camera_xml(name: str, camera: dict) -> str:
    """Build one MJCF camera that looks from ``pos`` toward ``target``."""
    up = camera.get("up", (0.0, 0.0, 1.0))
    quat = lookat_quat(camera["pos"], camera["target"], up)
    return (
        f'<camera name="{name}" pos="{xml_values(camera["pos"])}" '
        f'quat="{xml_values(quat)}" fovy="{camera["fovy"]}" />'
    )


def load_manifest(asset_root: Path, name: str) -> dict:
    path = asset_root / name / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing converted asset manifest: {path}\n"
            "Convert the SimReady USD sources first; the source revisions are in "
            f"{ROOT / 'configs/bus_table_scene.json'}."
        )
    return json.loads(path.read_text())


def visual_color(record: dict, default) -> tuple[float, float, float]:
    """Use a manifest material color unless it is the texture placeholder."""
    color = record.get("color") or default
    if min(color) > 0.98 and min(default) < 0.98:
        return tuple(default)
    return tuple(color)


def inertial_xml(size, mass: float) -> str:
    a, b, c = size
    ixx = mass / 12.0 * (b * b + c * c)
    iyy = mass / 12.0 * (a * a + c * c)
    izz = mass / 12.0 * (a * a + b * b)
    return (
        f'<inertial pos="0 0 {c / 2.0:.6f}" mass="{mass}" '
        f'diaginertia="{ixx:.6g} {iyy:.6g} {izz:.6g}"/>'
    )


def xml_values(values) -> str:
    return " ".join(f"{value:.12g}" for value in values)


def tool_site_xml(name: str, pos, yaw_deg: float) -> str:
    # Rz(yaw) @ Rx(pi). Site +Z is the approach axis and +Y is the jaw axis.
    c, _, _, s = quat_yaw(yaw_deg)
    return (f'<site name="{name}" pos="{xml_values(pos)}" quat="{xml_values((0, c, s, 0))}" '
            f'size="0.003" group="{REFERENCE_GROUP}" />')


def cup_shell_xml(name: str, size_m, spec: dict) -> tuple[str, list[str]]:
    """Build a cup floor, thin wall sectors, and an external handle."""
    shell = spec["cup_shell"]
    center_x, center_y = spec["grasp"]["rim"]["center_xy_m"]
    radius = size_m[0] / 2
    inner, bottom, top = shell["inner_radius_m"], shell["bottom_m"], size_m[2]
    if not 0 < inner < radius or not 0 < bottom < top:
        raise ValueError(f"invalid hollow cup dimensions for {name}")
    sectors = 24
    angle = math.pi / sectors
    vertices = [
        coordinate
        for z in (0.0, top)
        for r in (inner, radius)
        for sign in (-1, 1)
        for coordinate in (r * math.cos(angle), sign * r * math.sin(angle), z)
    ]
    mesh_name = f"{name}_wall"
    mesh = f'<mesh name="{mesh_name}" vertex="{xml_values(vertices)}" />'
    geoms = [
        f'<geom name="{name}_floor" type="cylinder" pos="{xml_values((center_x, center_y, bottom / 2))}" '
        f'size="{xml_values((radius, bottom / 2))}" {CONTACT} condim="4" />'
    ]
    for index in range(sectors):
        quat = quat_yaw(360.0 * index / sectors)
        geoms.append(
            f'<geom name="{mesh_name}_{index:02d}" type="mesh" mesh="{mesh_name}" '
            f'pos="{xml_values((center_x, center_y, 0.0))}" quat="{xml_values(quat)}" {CONTACT} condim="4" />'
        )
    handle = ((0, -0.012, 0.055), (0, -0.030, 0.050), (0, -0.034, 0.036),
              (0, -0.027, 0.020), (0, -0.012, 0.014))
    for index, (start, end) in enumerate(zip(handle, handle[1:])):
        geoms.append(
            f'<geom name="{name}_handle_{index}" type="capsule" fromto="{xml_values((*start, *end))}" '
            f'size="{shell["handle_radius_m"]}" {CONTACT} condim="4" />'
        )
    return mesh, geoms


def build_scene_xml(config: dict, asset_root: Path, robot_xml: Path, *, seed: int = 0) -> tuple[str, dict]:
    """Compose robot and tableware MJCF and return the scaled geometry and initial layout."""
    asset_root = asset_root.resolve()
    robot_xml = robot_xml.resolve()
    xml = robot_xml.read_text()
    xml = xml.replace('meshdir="meshes"', f'meshdir="{robot_xml.parent / "meshes"}"')
    xml = assign_xml_group(xml, "geom", REFERENCE_GEOM, REFERENCE_GROUP)
    xml = assign_xml_group(xml, "site", REFERENCE_SITE, REFERENCE_GROUP)

    asset_lines = []
    object_assets = {}
    sizes_m = {}
    for name, spec in config["objects"].items():
        manifest = load_manifest(asset_root, name)
        scale = spec.get("scale_xyz", (1, 1, 1))
        sizes_m[name] = np.multiply(manifest["size"], scale).tolist()
        visuals = []
        for index, record in enumerate(manifest["visual"]):
            mesh_name = f"{name}_vis_{index}"
            material_name = f"{name}_mat_{index}"
            asset_lines.append(
                f'<mesh name="{mesh_name}" file="{asset_root / name / record["file"]}" '
                f'scale="{xml_values(scale)}" />'
            )
            red, green, blue = visual_color(record, spec["color"])
            asset_lines.append(
                f'<material name="{material_name}" rgba="{red} {green} {blue} 1" '
                'specular="0.25" shininess="0.35" />'
            )
            visuals.append((mesh_name, material_name))
        colliders = []
        if spec["collision"] == "mesh":
            colliders.append((f"{name}_col", "collision/hull.obj"))
        elif spec["collision"] == "asset":
            parts = (manifest.get("collision") or {}).get("parts")
            if not parts:
                raise ValueError(f"{name} requires source collision parts. Reconvert {asset_root / name}.")
            colliders.extend((f"{name}_col_{index:02d}", part["file"]) for index, part in enumerate(parts))
        for mesh_name, filename in colliders:
            asset_lines.append(
                f'<mesh name="{mesh_name}" file="{asset_root / name / filename}" '
                f'scale="{xml_values(scale)}" />'
            )
        shell_geoms = []
        if spec["collision"] == "hollow_cup":
            mesh, shell_geoms = cup_shell_xml(name, sizes_m[name], spec)
            asset_lines.append(mesh)
        object_assets[name] = {"manifest": manifest, "visuals": visuals, "colliders": colliders, "shell_geoms": shell_geoms}

    basket_manifest = load_manifest(asset_root, "basket")
    basket = config["basket"]
    basket_scale = basket.get("scale_xyz", (1, 1, 1))
    sizes_m["basket"] = np.multiply(basket_manifest["size"], basket_scale).tolist()
    layout = sample_layout(config, sizes_m, seed)
    basket_visuals = []
    for index, record in enumerate(basket_manifest["visual"]):
        mesh_name = f"basket_vis_{index}"
        material_name = f"basket_mat_{index}"
        asset_lines.append(
            f'<mesh name="{mesh_name}" file="{asset_root / "basket" / record["file"]}" '
            f'scale="{xml_values(basket_scale)}" />'
        )
        red, green, blue = basket["color"]
        asset_lines.append(
            f'<material name="{material_name}" rgba="{red} {green} {blue} 1" '
            'specular="0.35" shininess="0.5" />'
        )
        basket_visuals.append((mesh_name, material_name))

    table = config["table"]
    red, green, blue = table["color"]
    asset_lines.append(
        f'<material name="table_mat" rgba="{red} {green} {blue} 1" />'
    )
    xml = xml.replace("</asset>", "\n    " + "\n    ".join(asset_lines) + "\n  </asset>", 1)

    top_z = table["top_z"]
    world = [
        f'<geom name="table" type="box" pos="{table["center_xy"][0]} '
        f'{table["center_xy"][1]} {top_z / 2.0}" '
        f'size="{table["half_size_xy"][0]} {table["half_size_xy"][1]} {top_z / 2.0}" '
        'material="table_mat" contype="1" conaffinity="1" friction="1.0 0.02 0.0001" solref="0.004 1" />'
    ]

    bx, by, bz = sizes_m["basket"]
    hx, hy = np.array([bx, by]) / 2.0 - basket.get("wall_inset_xy_m", (0.0, 0.0))
    wall = float(basket["wall_m"])
    basket_inner_half = np.array([hx, hy]) - 2.0 * wall
    if wall <= 0 or np.any(basket_inner_half <= 0):
        raise ValueError("basket collision walls must leave room inside the basket")
    basket_pos = basket["pos_xy"]
    basket_quat = quat_yaw(basket["yaw_deg"])
    world.append(
        f'<body name="basket" pos="{basket_pos[0]} {basket_pos[1]} {top_z}" '
        f'quat="{basket_quat[0]} {basket_quat[1]} {basket_quat[2]} {basket_quat[3]}">'
    )
    for mesh_name, material_name in basket_visuals:
        world.append(
            f'  <geom name="{mesh_name}" type="mesh" mesh="{mesh_name}" '
            f'material="{material_name}" contype="0" conaffinity="0" group="1" />'
        )
    floor_half = 0.002
    world.extend([
        f'  <geom name="basket_floor" type="box" pos="0 0 {floor_half}" '
        f'size="{hx:.6f} {hy:.6f} {floor_half}" {CONTACT} />',
        f'  <geom name="basket_wall_xp" type="box" pos="{hx - wall:.6f} 0 {bz / 2.0:.6f}" '
        f'size="{wall:.6f} {hy:.6f} {bz / 2.0:.6f}" {CONTACT} />',
        f'  <geom name="basket_wall_xn" type="box" pos="{-hx + wall:.6f} 0 {bz / 2.0:.6f}" '
        f'size="{wall:.6f} {hy:.6f} {bz / 2.0:.6f}" {CONTACT} />',
        f'  <geom name="basket_wall_yp" type="box" pos="0 {hy - wall:.6f} {bz / 2.0:.6f}" '
        f'size="{hx:.6f} {wall:.6f} {bz / 2.0:.6f}" {CONTACT} />',
        f'  <geom name="basket_wall_yn" type="box" pos="0 {-hy + wall:.6f} {bz / 2.0:.6f}" '
        f'size="{hx:.6f} {wall:.6f} {bz / 2.0:.6f}" {CONTACT} />',
    ])
    for name, spec in config["objects"].items():
        if "release" not in spec:
            continue
        release, grasp = spec["release"], spec["grasp"]
        xy = np.asarray(release["pos_xy"])
        yaw = release["yaw_deg"]
        half = footprint_half_extents(sizes_m[name], yaw, spec.get("round_footprint", False))
        if np.any(np.abs(xy) + half >= basket_inner_half):
            raise ValueError(f"{name} release footprint does not fit inside the basket")
        pad_x, pad_y, pad_z = grasp["pad_center_m"]
        pad_xy = xy + rotate_xy(yaw) @ [pad_x, pad_y]
        bottom_z = release.get("bottom_z_m", bz + basket["release_clearance_m"])
        if bottom_z <= 2.0 * floor_half:
            raise ValueError(f"{name} release bottom must be above the basket floor")
        world.append(tool_site_xml(
            f"{name}_release", (*pad_xy, bottom_z + pad_z),
            yaw + grasp["yaw_deg"],
        ))
    world.append("</body>")

    for name, spec in config["objects"].items():
        size = sizes_m[name]
        pose = layout[name]
        world.append(
            f'<body name="{name}" pos="{xml_values((*pose.pos_xy_m, top_z))}" '
            f'quat="{xml_values(quat_yaw(pose.yaw_deg))}">'
        )
        world.append(f'  <freejoint name="{name}_free" />')
        world.append("  " + inertial_xml(size, spec["mass_kg"]))
        for mesh_name, material_name in object_assets[name]["visuals"]:
            world.append(
                f'  <geom name="{mesh_name}" type="mesh" mesh="{mesh_name}" '
                f'material="{material_name}" contype="0" conaffinity="0" group="1" />'
            )
        if spec["collision"] in ("mesh", "asset"):
            for mesh_name, _ in object_assets[name]["colliders"]:
                world.append(
                    f'  <geom name="{mesh_name}" type="mesh" mesh="{mesh_name}" {CONTACT} condim="4" />'
                )
        elif spec["collision"] == "hollow_cup":
            world.extend(object_assets[name]["shell_geoms"])
        elif spec["collision"] == "cylinder":
            radius = max(size[0], size[1]) / 2.0
            half_height = size[2] / 2.0
            world.append(
                f'  <geom name="{name}_col" type="cylinder" '
                f'size="{radius:.6f} {half_height:.6f}" pos="0 0 {half_height:.6f}" '
                f'{CONTACT} condim="4" />'
            )
        else:
            raise ValueError(f"unsupported collision shape for {name}: {spec['collision']}")
        if "grasp" in spec:
            grasp = spec["grasp"]
            world.append(tool_site_xml(f"{name}_grasp", grasp["pad_center_m"], grasp["yaw_deg"]))
        world.append("</body>")

    for name, camera in config["cameras"].items():
        mount = camera.get("mount", "world")
        if mount == "world":
            world.append(camera_xml(name, camera))
        elif mount == "gripper":
            xml = insert_body_child(xml, "grip_base_link", camera_xml(name, camera))
        else:
            raise ValueError(f"unsupported camera mount for {name}: {mount}")
    world.extend([
        '<light name="key" pos="0.6 -0.5 1.2" dir="-0.4 0.3 -1" directional="true" '
        'diffuse="0.75 0.75 0.75" />',
        '<light name="fill" pos="0.1 0.6 0.8" dir="0.2 -0.4 -0.8" directional="true" '
        'diffuse="0.35 0.35 0.38" />',
    ])
    xml = xml.replace("</worldbody>", "\n    " + "\n    ".join(world) + "\n  </worldbody>", 1)
    return xml, {"objects": object_assets, "basket": basket_manifest, "sizes_m": sizes_m, "layout": layout}


def reset_scene(
    model: mujoco.MjModel, data: mujoco.MjData, config: dict, layout: dict[str, SpawnPose],
) -> None:
    """Clear the previous episode and update the robot, free bodies, and tool sites."""
    if layout.keys() != config["objects"].keys():
        raise ValueError("bus-table reset requires a pose for each configured object")
    mujoco.mj_resetData(model, data)
    for index, value in enumerate(config["robot"]["home_q_rad"]):
        data.joint(f"joint{index + 1}").qpos[0] = value
    slide_m = float(config["robot"]["gripper_opening_m"])
    for side in ("right", "left"):
        data.joint(f"grip_gripper_slide_joint_{side}").qpos[0] = slide_m
    top_z = config["table"]["top_z"]
    for name, pose in layout.items():
        data.joint(f"{name}_free").qpos[:] = (*pose.pos_xy_m, top_z, *quat_yaw(pose.yaw_deg))
    mujoco.mj_forward(model, data)
