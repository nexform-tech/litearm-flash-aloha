#!/usr/bin/env python3
"""Record a worker slice of the BUS TABLE layout plan as LeRobot v3 data."""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from occlusion_masking.collection.bus_table import collect  # noqa: E402


def parse_deadline(value: str) -> float:
    """Accept an epoch timestamp or a local HH:MM time on the current day."""
    try:
        return float(value)
    except ValueError:
        pass
    target = datetime.strptime(value, "%H:%M").time()
    today = datetime.now()
    deadline = datetime.combine(today.date(), target)
    return deadline.timestamp()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bus_table_scene.json")
    parser.add_argument("--asset-root", type=Path,
                        default=ROOT / "data/bus_table_scene_20261127_rim/assets")
    parser.add_argument("--robot-xml", type=Path,
                        default=ROOT.parent / "litearm-vla-sim/isaac_usd/mjcf/litearm7_gripper.xml")
    parser.add_argument("--kinematics", type=Path,
                        default=ROOT.parent.parent / "sim/mujoco_sim_system/src/litearm_mujoco/kinematics.py")
    parser.add_argument("--reference-contract", type=Path,
                        default=ROOT.parent / "lerobot_robot_litearm/src/lerobot_robot_litearm/"
                                             "_hardware/contract.py")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh worker directory")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--deadline", required=True,
                        help="epoch seconds or local HH:MM; no episode starts after it")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--encoder-threads", type=int, default=2)
    parser.add_argument("--episode-timeout-s", type=int, default=150,
                        help="wall-clock budget per planned seed (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="stop after this many planned episodes")
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        parser.error("--worker-index must be in [0, --workers)")
    if args.fps < 1 or args.width < 1 or args.height < 1:
        parser.error("--fps, --width and --height must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.episode_timeout_s < 1:
        parser.error("--episode-timeout-s must be positive")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a fresh or empty directory")
    args.deadline = parse_deadline(args.deadline)
    if args.deadline <= time.time():
        parser.error("--deadline is in the past")
    for path in (args.config, args.robot_xml, args.kinematics, args.reference_contract, args.plan):
        if not path.expanduser().is_file():
            parser.error(f"required input does not exist: {path}")
    args.config = args.config.expanduser().resolve()
    args.asset_root = args.asset_root.expanduser().resolve()
    args.robot_xml = args.robot_xml.expanduser().resolve()
    args.kinematics = args.kinematics.expanduser().resolve()
    args.reference_contract = args.reference_contract.expanduser().resolve()
    args.plan = args.plan.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    summary = collect(args)
    print(f"dataset {args.repo_id}: {summary['total_episodes']} episodes, "
          f"{summary['total_frames']} frames at {args.out}")


if __name__ == "__main__":
    main()
