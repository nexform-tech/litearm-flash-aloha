#!/usr/bin/env python3
"""Plan evenly spread BUS TABLE episode starts and draw the layout overview."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from occlusion_masking.collection.bus_table import load_sizes, write_layout_plan  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bus_table_scene.json")
    parser.add_argument("--asset-root", type=Path,
                        default=ROOT / "data/bus_table_scene_20261127_rim/assets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool-size", type=int, default=20000)
    parser.add_argument("--count", type=int, default=700)
    args = parser.parse_args()
    if args.pool_size < 1 or args.count < 1:
        parser.error("--pool-size and --count must be positive")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a fresh or empty directory")
    try:
        config = json.loads(args.config.read_text())
        sizes_m = load_sizes(config, args.asset_root.resolve())
        summary = write_layout_plan(config, sizes_m, args.asset_root.resolve(), args.out,
                                    args.pool_size, args.count)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({key: summary[key] for key in
                      ("pool_size", "selected_count", "split_counts", "cell_counts")}, indent=2))
    print(f"wrote {args.out / 'layout_plan.json'}")


if __name__ == "__main__":
    main()
