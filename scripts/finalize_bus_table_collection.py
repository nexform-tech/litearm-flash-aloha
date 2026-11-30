#!/usr/bin/env python3
"""Aggregate BUS TABLE LeRobot shards and report accepted start distribution."""
from __future__ import annotations

import argparse
import json
import shutil
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from occlusion_masking.collection.bus_table import (  # noqa: E402
    contiguous_splits,
    merge_shard_summaries,
    write_coverage_overview,
    write_dataset_metadata,
    write_layout_overview,
)


def shard_rows(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("worker*/summary.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bus_table_scene.json")
    parser.add_argument("--asset-root", type=Path,
                        default=ROOT / "data/bus_table_scene_20261127_rim/assets")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    config = json.loads(args.config.read_text())
    plan = json.loads(args.plan.read_text())
    sizes_m = plan["sizes_m"]
    rows = shard_rows(root)
    if not rows:
        raise SystemExit(f"no worker summaries under {root}")
    accepted, rejected = merge_shard_summaries(rows)
    for row in rows:
        print(f"worker {row['worker_index']}: {len(row['accepted'])} accepted, "
              f"{len(row['rejected'])} rejected", flush=True)

    destination = root / "lerobot_v3"
    sources = [root / f"worker{row['worker_index']}" / "lerobot_v3" for row in rows
               if row["total_episodes"] > 0]
    if not sources:
        raise SystemExit("no shard recorded an episode")
    if len(sources) == 1:
        shutil.copytree(sources[0], destination)
    else:
        from lerobot.datasets.aggregate import aggregate_datasets
        started = time.monotonic()
        aggregate_datasets(
            [row["repo_id"] for row in rows if row["total_episodes"] > 0],
            args.repo_id,
            roots=sources,
            aggr_root=destination,
        )
        print(f"aggregated {len(sources)} shards in {time.monotonic() - started:.1f}s", flush=True)

    meta_dir = destination / "meta"
    source_catalog = [
        {
            "worker_index": row["worker_index"], "repo_id": row["repo_id"],
            "root": str(root / f"worker{row['worker_index']}"),
            "accepted": len(row["accepted"]), "rejected": len(row["rejected"]),
            "dataset_episodes": row["total_episodes"],
        }
        for row in rows
    ]
    metadata = write_dataset_metadata(meta_dir, config, accepted, source_catalog)
    splits = contiguous_splits(accepted)
    if splits is None:
        # The held-out cell can interleave with training episodes across shards.
        splits = {"all": f"0:{len(accepted)}"}

    # Provenance and distribution evidence travel with the dataset.
    overview_dir = root / "initial_positions"
    overview_dir.mkdir(exist_ok=True)
    layouts = [episode["layout"] for episode in accepted]
    write_layout_overview(overview_dir / "initial_positions_overview.png", config, sizes_m, layouts,
                          f"Accepted episode starting centers ({len(layouts)} episodes)")
    coverage = write_coverage_overview(overview_dir / "initial_positions_coverage.png",
                                       config, layouts)
    import csv
    with (overview_dir / "initial_positions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "dataset_episode", "seed", "split", "cell", "object", "x_m", "y_m", "yaw_deg",
        ))
        writer.writeheader()
        for episode in accepted:
            for name, pose in episode["layout"].items():
                writer.writerow({
                    "dataset_episode": episode["dataset_episode"], "seed": episode["seed"],
                    "split": episode["split"], "cell": "".join(str(value) for value in episode["cell"]),
                    "object": name, "x_m": pose["pos_xy_m"][0], "y_m": pose["pos_xy_m"][1],
                    "yaw_deg": pose["yaw_deg"],
                })
    plan_dir = args.plan.expanduser().resolve().parent
    for name in ("layout_plan.json", "layout_overview.png", "layout_coverage.png",
                 "layout_plan_summary.json"):
        source = plan_dir / name
        if source.is_file():
            shutil.copy2(source, overview_dir / name)
    collection = {
        "evidence_kind": "mujoco_bus_table_lerobot_v3",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": str(destination), "repo_id": args.repo_id,
        "task": rows[0]["task"], "fps": rows[0]["fps"],
        "image_size_wh": rows[0]["image_size_wh"], "cameras": rows[0]["cameras"],
        "state_names": rows[0]["state_names"], "state_units": rows[0]["state_units"],
        "action_units": rows[0]["action_units"],
        "gripper_note": "gripper.pos is the simulated LiteGrip slide travel in metres; "
                         "the seven arm entries are radians",
        "plan": str(args.plan.expanduser().resolve()), "splits": splits,
        "catalog": metadata["catalog"], "scene_snapshot": metadata["scene"],
        "source_catalog": metadata["sources"],
        "accepted_count": len(accepted), "rejected_count": len(rejected),
        "split_counts": {split: sum(row["split"] == split for row in accepted)
                         for split in ("train", "test")},
        "cell_counts": {
            f"{cell[0]}{cell[1]}": sum(tuple(row["cell"]) == cell for row in accepted)
            for cell in ((0, 0), (0, 1), (1, 0), (1, 1))
        },
        "coverage": coverage,
        "accepted": accepted, "rejected": rejected,
    }
    (root / "collection.json").write_text(json.dumps(collection, indent=2) + "\n")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import write_info
    dataset = LeRobotDataset(args.repo_id, root=destination)
    dataset.meta.info["splits"] = splits
    write_info(dataset.meta.info, destination)
    sample = dataset[0]
    validation = {
        "repo_id": args.repo_id, "root": str(destination),
        "num_episodes": dataset.num_episodes, "num_frames": len(dataset),
        "splits": splits, "catalog": metadata["catalog"],
        "features": {key: value for key, value in dataset.features.items()},
        "sample_keys": sorted(sample),
        "sample_state_shape": list(sample["observation.state"].shape),
        "sample_action_shape": list(sample["action"].shape),
        "sample_front_shape": list(sample["observation.images.front"].shape),
        "sample_wrist_shape": list(sample["observation.images.wrist"].shape),
        "episode_counts_match": dataset.num_episodes == len(accepted),
    }
    (root / "dataset_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps({key: validation[key] for key in
                      ("num_episodes", "num_frames", "sample_keys", "sample_state_shape",
                       "sample_front_shape", "episode_counts_match")}, indent=2))


if __name__ == "__main__":
    main()
