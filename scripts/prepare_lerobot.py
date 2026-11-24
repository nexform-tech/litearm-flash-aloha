#!/usr/bin/env python3
"""Inspect and apply Flash ALOHA masking to a local LeRobot Dataset v3.0."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occlusion_masking.lerobot_workflow import (
    AUDIT_PATH, FlashTransform, camera_sizes, export_dataset, open_dataset, preview_flash, read_info,
)


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="read the local metadata and show camera/state fields")
    inspect.add_argument("--root", type=Path, required=True)
    flash = commands.add_parser("flash", help="apply a deterministic region or FK projection strategy")
    flash.add_argument("--root", type=Path, required=True)
    flash.add_argument("--video-backend", choices=("torchcodec", "pyav"), default="torchcodec")
    flash.add_argument("--config", type=Path, required=True)
    flash.add_argument("--strategy", required=True)
    flash.add_argument("--joint-unit", choices=("rad", "deg"), help="required for projected masks")
    flash.add_argument("--preview-episode", type=int, help="save comparison PNGs for this episode")
    flash.add_argument("--output", type=Path, required=True, help="a fresh local output path")
    args = parser.parse_args()
    try:
        result = run(args)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


def run(args: argparse.Namespace) -> dict:
    root = args.root.resolve()
    if args.command == "inspect":
        info = read_info(root)
        keys = ("codebase_version", "robot_type", "fps", "total_episodes", "total_frames", "splits", "features")
        return {**{key: info[key] for key in keys}, "export_audit": (root / AUDIT_PATH).is_file()}

    config = args.config.resolve()
    output = args.output.resolve()
    dataset = open_dataset(root, args.video_backend)
    transform = FlashTransform(
        config, args.strategy, camera_sizes(dataset.features),
        dataset.features.get("observation.state", {}).get("names") or [], args.joint_unit,
    )
    if args.preview_episode is not None:
        return preview_flash(dataset, transform, args.preview_episode, output)
    return export_dataset(
        dataset, output, lambda _episode, _index, frame, rgb: transform(rgb, frame.get("observation.state")),
        {"method": "flash-aloha", "config": str(config), "flash_contract": transform.contract()},
    )


if __name__ == "__main__":
    main()
