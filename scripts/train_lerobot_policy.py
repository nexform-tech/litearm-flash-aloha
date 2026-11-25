#!/usr/bin/env python3
"""Train a LeRobot policy from one local Dataset v3 split or export loss metrics."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METRICS = {"loss": "loss", "grdn": "gradient_norm", "lr": "learning_rate",
           "updt_s": "update_seconds", "data_s": "data_seconds"}
STEP = re.compile(r"Training:.*?\|\s*(\d+)/\d+\s+\[")
VALUES = re.compile(r"\b(step|loss|grdn|lr|updt_s|data_s):(\S+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def export_metrics(log: Path, output: Path) -> None:
    with log.open(encoding="utf-8") as source, output.open("x", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=["step", "step_label", *METRICS.values()])
        writer.writeheader()
        for line in source:
            line = ANSI.sub("", line)
            values = dict(VALUES.findall(line))
            if "step" not in values or "loss" not in values:
                continue
            label = values["step"]
            exact = STEP.search(line)
            # The logger rounds some steps to labels such as 2K.
            step = exact[1] if exact else (label if label.isdigit() else "")
            writer.writerow({"step": step, "step_label": label,
                             **{column: values.get(key, "") for key, column in METRICS.items()}})


def training_episode_ids(dataset, split: str) -> list[int]:
    span = dataset.meta.info.get("splits", {}).get(split)
    if not isinstance(span, str) or re.fullmatch(r"\d+:\d+", span) is None:
        raise ValueError(f"expected a start:end span for split {split!r} in meta/info.json")
    begin, end = map(int, span.split(":"))
    if not 0 <= begin < end <= dataset.num_episodes:
        raise ValueError(f"split {split!r} is outside the dataset episode range")
    return list(range(begin, end))


def train(args) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from occlusion_masking.lerobot_workflow import open_dataset

    config = json.loads(args.config.read_text(encoding="utf-8"))
    dataset_config = config.setdefault("dataset", {})
    source = open_dataset(args.dataset_root.resolve(), dataset_config.get("video_backend", "torchcodec"))
    episode_ids = training_episode_ids(source, args.split)
    run = args.out.resolve()
    run.mkdir(parents=True, exist_ok=False)
    from lerobot.datasets.dataset_tools import split_dataset

    dataset = source
    if len(episode_ids) < source.num_episodes:
        dataset = split_dataset(source, {"train": episode_ids}, output_dir=run / "dataset")["train"]
    expected_frames = sum(source.meta.episodes[index]["length"] for index in episode_ids)
    if (dataset.num_episodes, dataset.num_frames) != (len(episode_ids), expected_frames):
        raise ValueError("the prepared training split disagrees with the source metadata")
    training_data = run / "training_data.json"
    write_json(training_data, {
        "source_repo_id": source.repo_id, "source_dataset": str(source.root),
        "source_split": args.split, "source_episode_ids": episode_ids,
        "repo_id": dataset.repo_id, "root": str(dataset.root),
        "episodes": dataset.num_episodes, "frames": dataset.num_frames,
        "fps": dataset.fps, "camera_keys": dataset.meta.camera_keys,
    })

    # LeRobot reads normalization statistics from the prepared dataset root.
    dataset_config.update(repo_id=dataset.repo_id, root=str(dataset.root), episodes=None)
    config["policy"]["push_to_hub"] = False
    config.setdefault("wandb", {})["enable"] = False
    config["output_dir"] = str(run / "train")
    if args.steps is not None:
        config["steps"] = args.steps
        config["log_freq"] = min(config.get("log_freq", args.steps), args.steps)
    config_path = run / "train_config.json"
    write_json(config_path, config)
    env = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "disabled",
           "ACCELERATE_MIXED_PRECISION": args.mixed_precision}
    command = [sys.executable, "-m", "lerobot.scripts.lerobot_train", f"--config_path={config_path}"]
    command_path = run / "train_command.sh"
    with command_path.open("x", encoding="utf-8") as stream:
        stream.write(shlex.join(["env", *(f"{key}={value}" for key, value in env.items()), *command]) + "\n")
    log = run / "train.log"
    print(f"Training {dataset.num_episodes} episodes, {dataset.num_frames} frames. Log at {log}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, env={**os.environ, **env}, stdout=stream, stderr=subprocess.STDOUT)
    metrics = run / "train_metrics.csv"
    export_metrics(log, metrics)
    if result.returncode:
        raise SystemExit(f"LeRobot exited with status {result.returncode}. See {log}")
    last = run / "train" / "checkpoints" / "last" / "pretrained_model"
    if config.get("save_checkpoint", True) and not (last / "config.json").is_file():
        raise FileNotFoundError(f"expected the final LeRobot checkpoint at {last}")
    write_json(run / "artifacts.json", {
        "training_data": training_data.name, "config": config_path.name, "command": command_path.name,
        "log": log.name, "metrics": metrics.name,
        "checkpoint": str(last.resolve().relative_to(run)) if last.is_dir() else None,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    start = modes.add_parser("train")
    start.add_argument("--dataset-root", type=Path, required=True)
    start.add_argument("--config", type=Path, required=True, help="LeRobot training configuration JSON")
    start.add_argument("--out", type=Path, required=True, help="fresh run directory")
    start.add_argument("--split", default="train")
    start.add_argument("--steps", type=int, help="override the number of optimizer steps")
    start.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"), default="no")
    metrics = modes.add_parser("metrics")
    metrics.add_argument("--log", type=Path, required=True)
    metrics.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "metrics":
        export_metrics(args.log, args.out)
    else:
        if args.steps is not None and args.steps < 1:
            parser.error("--steps must be positive")
        train(args)


if __name__ == "__main__":
    main()
