#!/usr/bin/env python3
"""Package synchronized Isaac recordings and audit complete native LeRobot v3 runs."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
import av
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occlusion_masking.lerobot_workflow import open_dataset

CAMERAS = ("observation.images.wrist", "observation.images.front")
STATE = "observation.state"
ACTION = "action"


def save_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def parse_json(path):
    return json.loads(path.read_text())


def recover_isaac(plans: Path, captures: list[Path], output: Path) -> None:
    plan = parse_json(plans / "plans.json")
    planned = {row["episode"]: row for row in plan["episodes"]}
    accepted = {}
    attempt_count = 0
    for capture in captures:
        with (capture / "attempts.jsonl").open() as log:
            for line in log:
                record = json.loads(line)
                attempt_count += 1
                if not record["success"]:
                    continue
                slot = record["episode"]
                expected = planned[slot]
                if slot in accepted or (record["split"], record["cell"]) != (expected["split"], expected["cell"]):
                    raise ValueError(f"unexpected or repeated plan slot {slot} in {capture}")
                source = capture / record["source"]
                for file in ("trajectory.npz", "front.mkv", "wrist.mkv"):
                    if not (source / file).is_file():
                        raise FileNotFoundError(source / file)
                accepted[slot] = {**record, "source": str(source)}
    if not accepted:
        raise ValueError("no completed RTX captures in the supplied logs")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "recording.json", {
        **plan, "probe": False, "physics_only": False, "physics_fps": 120,
        "evidence_kind": "isaac_sim_physx_scripted_with_rtx", "requested": len(planned),
        "capture_roots": [str(path) for path in captures], "attempt_count": attempt_count,
        "missing_slots": sorted(set(planned) - set(accepted)),
        "episodes": sorted(accepted.values(), key=lambda row: (row["split"] != "train", row["episode"])),
    })
    print(f"Recovered {len(accepted)}/{len(planned)} slots from {attempt_count} logged attempts", flush=True)


def export_isaac(raw: Path, output: Path) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import write_info

    manifest = parse_json(raw / "recording.json")
    if manifest["probe"] or manifest.get("physics_only") or not manifest["episodes"]:
        raise ValueError("provide an accepted Isaac video recording")
    accepted = sorted(manifest["episodes"], key=lambda row: (row["split"] != "train", row["episode"]))
    if any(not row["success"] or row["split"] not in {"train", "test"} for row in accepted):
        raise ValueError("only successful train and test episodes can be exported")
    output.mkdir(parents=True, exist_ok=False)
    height, width = manifest["frame_size_wh"][::-1]
    fps = manifest["fps"]
    vectors = {"dtype": "float32", "shape": (8,), "names": manifest["state_names"]}
    features = {STATE: vectors, ACTION: vectors}
    for key in CAMERAS:
        features[key] = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
    target = output / "lerobot_v3"
    writer = LeRobotDataset.create("local/litearm_flash_red_cube_isaac", fps, features,
                                   robot_type="litearm_grip_camera", root=target,
                                   streaming_encoding=True, vcodec="h264", encoder_threads=2)
    records = []
    try:
        for index, record in enumerate(accepted):
            source = raw / record["source"]
            trace = source / "trajectory.npz"
            with np.load(trace) as arrays, ExitStack() as files:
                decoders = []
                for camera in ("wrist", "front"):
                    container = files.enter_context(av.open(str(source / f"{camera}.mkv")))
                    stream = container.streams.video[0]
                    if (stream.width, stream.height, stream.average_rate) != (width, height, fps):
                        raise ValueError(f"{source}: {camera} video disagrees with the capture manifest")
                    decoders.append(container.decode(video=0))
                wrist, front = decoders
                for q, action, w, f in zip(arrays["state"], arrays["action"], wrist, front, strict=True):
                    writer.add_frame({STATE: q, ACTION: action, "task": manifest["task"],
                                      CAMERAS[0]: w.to_ndarray(format="rgb24"),
                                      CAMERAS[1]: f.to_ndarray(format="rgb24")})
            writer.save_episode()
            records.append({**record, "source_episode": record["episode"], "episode": index,
                            "trace": str(trace.resolve())})
            print(f"V3 {index + 1}/{len(accepted)}", flush=True)
    finally:
        writer.finalize()
    train = sum(row["split"] == "train" for row in records)
    splits = {"train": f"0:{train}", "test": f"{train}:{len(records)}"}
    writer.meta.info["splits"] = splits
    write_info(writer.meta.info, target)
    summary = {**manifest, "episodes": records, "dataset": str(target), "repo_id": writer.repo_id,
               "image_size_wh": [width, height], "splits": splits,
               "total_frames": writer.meta.total_frames}
    save_json(output / "collection.json", summary)
    save_json(target / "meta/flash_aloha_simulation.json",
              {key: value for key, value in summary.items() if key != "episodes"})


def verify_videos(dataset, width: int, height: int) -> dict:
    report = {}
    for key in CAMERAS:
        shards = defaultdict(list)
        for episode in dataset.meta.episodes:
            index = episode["episode_index"]
            shards[dataset.meta.get_video_file_path(index, key)].append(episode)
        total = 0
        max_error = 0.0
        for path, rows in shards.items():
            start_key, end_key = f"videos/{key}/from_timestamp", f"videos/{key}/to_timestamp"
            rows.sort(key=lambda row: row[start_key])
            expected = sum(row["length"] for row in rows)
            video_index = 0
            for row in rows:
                if (abs(row[start_key] - video_index / dataset.fps) > 0.001
                        or abs(row[end_key] - (video_index + row["length"]) / dataset.fps) > 0.001):
                    raise ValueError(f"{path}: incorrect episode video offset {row['episode_index']}")
                video_index += row["length"]
            with av.open(str(dataset.root / path)) as container:
                stream = container.streams.video[0]
                if (stream.width, stream.height, stream.average_rate) != (width, height, dataset.fps):
                    raise ValueError(f"{path}: unexpected camera stream geometry or frame rate")
                index = 0
                for frame in container.decode(video=0):
                    error = abs(frame.time - index / dataset.fps)
                    max_error = max(max_error, error)
                    index += 1
                if index != expected:
                    raise ValueError(f"{path}: decoded {index}, expected {expected} frames")
            total += expected
        if max_error > 0.001 or total != len(dataset):
            raise ValueError(f"{key}: video frame/time mismatch")
        report[key] = {"decoded_frames": total, "shards": len(shards), "max_pts_error_s": max_error}
    return report


def verify(run: Path) -> None:
    summary = parse_json(run / "collection.json")
    dataset_root = run / "lerobot_v3"
    if not dataset_root.is_dir():
        dataset_root = Path(summary["dataset"])
    dataset = open_dataset(dataset_root, "torchcodec")
    records = summary["episodes"]
    width, height = summary["image_size_wh"]
    if (dataset.meta.total_episodes != len(records) or len(dataset) != summary["total_frames"]
            or dataset.meta.info["splits"] != summary["splits"] or dataset.fps != summary["fps"]):
        raise ValueError("native counts, splits, or FPS differ from the collection manifest")
    expected_names = [f"joint{i}.pos" for i in range(1, 8)] + ["gripper.pos"]
    for key in (STATE, ACTION):
        if list(dataset.features[key]["shape"]) != [8] or dataset.features[key]["names"] != expected_names:
            raise ValueError(f"{key} differs from the LiteArm reference schema")
    if set(dataset.meta.camera_keys) != set(CAMERAS):
        raise ValueError("unexpected camera features")
    data_path = dataset.root / "data"
    fields = [STATE, ACTION, "index", "episode_index", "frame_index", "timestamp"]
    table = pq.read_table(data_path, columns=fields).to_pydict()
    np.testing.assert_array_equal(table["index"], np.arange(len(dataset)))
    cells = defaultdict(set)
    split_range = {key: range(*map(int, interval.split(":"))) for key, interval in summary["splits"].items()}
    for row, episode in zip(records, dataset.meta.episodes, strict=True):
        index = episode["episode_index"]
        begin, end = episode["dataset_from_index"], episode["dataset_to_index"]
        length = end - begin
        trace = Path(row["trace"]) if "trace" in row else run / "traces" / f"episode_{index:04d}.npz"
        with np.load(trace) as source:
            np.testing.assert_array_equal(table[STATE][begin:end], source["state"])
            np.testing.assert_array_equal(table[ACTION][begin:end], source["action"])
        np.testing.assert_array_equal(table["timestamp"][begin:end],
                                      (np.arange(length) / dataset.fps).astype(np.float32))
        np.testing.assert_array_equal(table["frame_index"][begin:end], np.arange(length))
        assert row["success"] and row["episode"] == index and int(row["frames"]) == length
        assert all(value == index for value in table["episode_index"][begin:end])
        if index not in split_range[row["split"]]:
            raise ValueError(f"episode {index} lies outside its declared split")
        cells[row["split"]].add(tuple(row["cell"]))
    if cells["train"] & cells["test"]:
        raise ValueError("spatial holdout shares a grid cell with training")
    if len({tuple(row["start_xyz_m"]) for row in records}) != len(records):
        raise ValueError("duplicate start positions")
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        sample = dataset[index]
        assert sample["task"] == summary["task"]
        for camera in CAMERAS:
            assert tuple(sample[camera].shape) == (3, height, width)
    videos = verify_videos(dataset, width, height)
    result = {"codebase_version": dataset.meta.info["codebase_version"], "episodes": len(records),
              "frames": len(dataset), "fps": dataset.fps, "robot_type": dataset.meta.robot_type,
              "rgb_size_wh": [width, height], "split_cells": {key: len(value) for key, value in cells.items()},
              "split_rows": dict(summary["splits"]), "unique_start_positions": len(records),
              "action_state_timestamp_frame_indices_verified": True, "video_checks": videos,
              "lift_min_m": min(row["lift_m"] for row in records),
              "place_xy_p95_m": float(np.percentile([row["place_xy_error_m"] for row in records], 95)),
              "all_imported_episodes_success": True}
    report = run / "dataset_validation.json"
    if not report.exists():
        save_json(report, result)
    elif parse_json(report) != result:
        raise ValueError(f"new readback disagrees with the existing validation report: {report}")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    recovery = commands.add_parser("isaac-recover")
    recovery.add_argument("--plans", type=Path, required=True)
    recovery.add_argument("--capture", type=Path, action="append", required=True)
    recovery.add_argument("--out", type=Path, required=True)
    exporter = commands.add_parser("isaac-export")
    exporter.add_argument("--raw", type=Path, required=True)
    exporter.add_argument("--out", type=Path, required=True)
    validator = commands.add_parser("verify")
    validator.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "isaac-recover":
        recover_isaac(args.plans.resolve(), [capture.resolve() for capture in args.capture], args.out.resolve())
    elif args.command == "isaac-export":
        export_isaac(args.raw.resolve(), args.out.resolve())
    else:
        verify(args.run.resolve())


if __name__ == "__main__":
    main()
