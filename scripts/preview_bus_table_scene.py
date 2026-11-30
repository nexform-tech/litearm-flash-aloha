#!/usr/bin/env python3
"""Render a seeded reset of the single-arm bus-table scene.

The scene loads the combined LiteArm + LiteGrip MJCF, adds a table, four
tableware objects, and a fixed wire basket, and renders the configured cameras.
Reference and TCP visibility comes from ``occlusion_masking.simulation.visibility``
so this preview cannot diverge from the collectors and dataset rebuilds.

Inputs are the OBJ manifests produced by the SimReady conversion. The source
dataset, revision, path, and license for each asset are recorded in the scene
config and copied into the preview record.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from occlusion_masking.simulation.bus_table import BUS_TABLE_EXAMPLE_SEED, build_scene_xml, reset_scene  # noqa: E402
from occlusion_masking.simulation.visibility import (  # noqa: E402
    COLLISION_GROUP,
    OPERATOR_GROUP,
    REFERENCE_GEOM,
    REFERENCE_GROUP,
    REFERENCE_SITE,
    capture_option,
    set_reference_groups,
)


def verify_reference_groups(model: mujoco.MjModel) -> dict[str, int]:
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, REFERENCE_GEOM)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, REFERENCE_SITE)
    if geom < 0 or site < 0:
        raise SystemExit(f"combined robot MJCF lacks {REFERENCE_GEOM} or {REFERENCE_SITE}")
    if model.geom_group[geom] != REFERENCE_GROUP or model.site_group[site] != REFERENCE_GROUP:
        raise SystemExit("reference visibility contract was not applied")
    return {"geom_group": int(model.geom_group[geom]), "site_group": int(model.site_group[site])}


def render_views(model, data, cameras, out: Path, width: int, height: int) -> None:
    option = capture_option(operator=False)
    renderer = mujoco.Renderer(model, height, width)
    tiles = []
    try:
        for name in cameras:
            renderer.update_scene(data, camera=name, scene_option=option)
            rgb = renderer.render()
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(out / f"{name}.png"), image):
                raise OSError(f"failed to write {out / f'{name}.png'}")
            cv2.putText(image, name, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(image)
    finally:
        renderer.close()

    rows = [np.hstack(tiles[index:index + 2]) for index in range(0, len(tiles), 2)]
    if len(tiles) % 2:
        rows[-1] = np.hstack([rows[-1], np.zeros_like(tiles[0])])
    montage = np.vstack(rows)
    if not cv2.imwrite(str(out / "scene_montage.png"), montage):
        raise OSError(f"failed to write {out / 'scene_montage.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bus_table_scene.json")
    parser.add_argument("--asset-root", type=Path,
                        default=ROOT / "data/bus_table_scene_20261127_rim/assets")
    parser.add_argument("--robot-xml", type=Path,
                        default=ROOT.parent / "litearm-vla-sim/isaac_usd/mjcf/litearm7_gripper.xml")
    parser.add_argument("--seed", type=int, default=BUS_TABLE_EXAMPLE_SEED,
                        help="nonnegative episode layout seed (default: %(default)s)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    args.config = args.config.resolve()
    args.asset_root = args.asset_root.resolve()
    args.robot_xml = args.robot_xml.resolve()
    args.out = args.out.resolve()

    if args.width <= 0 or args.height <= 0:
        raise SystemExit("--width and --height must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        config = json.loads(args.config.read_text())
        scene_xml, assets = build_scene_xml(config, args.asset_root, args.robot_xml, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    model = mujoco.MjModel.from_xml_string(scene_xml)
    set_reference_groups(model)
    groups = verify_reference_groups(model)
    model.vis.global_.offwidth = max(args.width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(args.height, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    reset_scene(model, data, config, assets["layout"])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scene.xml").write_text(scene_xml)
    render_views(model, data, list(config["cameras"]), args.out, args.width, args.height)

    record = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": str(args.config),
        "asset_root": str(args.asset_root),
        "robot_xml": str(args.robot_xml),
        "scene_xml": str(args.out / "scene.xml"),
        "seed": args.seed,
        "layout": {name: asdict(pose) for name, pose in assets["layout"].items()},
        "basket_pose": {
            "pos_xyz_m": data.body("basket").xpos.tolist(),
            "quat_wxyz": data.body("basket").xquat.tolist(),
        },
        "sizes_m": assets["sizes_m"],
        "reset_qpos": data.qpos.tolist(),
        "visibility": {
            "collision_group": COLLISION_GROUP,
            "reference_group": REFERENCE_GROUP,
            "operator_group": OPERATOR_GROUP,
            "reference_geom": REFERENCE_GEOM,
            "reference_site": REFERENCE_SITE,
            **groups,
        },
        "assets": config.get("assets", {}),
    }
    (args.out / "preview.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote seed {args.seed} to {args.out}")
    print(f"reference visibility: group {groups['geom_group']} (geom), {groups['site_group']} (site)")


if __name__ == "__main__":
    main()
