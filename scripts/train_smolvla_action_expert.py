#!/usr/bin/env python3
"""Fine-tune the SmolVLA action expert on one local LeRobot Dataset v3 split.

The vision-language backbone stays frozen and only the action expert is
trained.  A local copy of the ``lerobot/smolvla_base`` configuration is written
with the dataset's own state and camera schema so that the saved checkpoint
consumes the eight LiteArm joint values and the two collection cameras.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_lerobot_policy import export_metrics  # noqa: E402

BASE_REPO = "lerobot/smolvla_base"


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def split_episodes(info: dict, selector: str) -> tuple[list[int], str]:
    if selector in info.get("splits", {}):
        selector = info["splits"][selector]
    try:
        begin, end = selector.split(":")
        begin, end = int(begin), int(end)
    except (AttributeError, ValueError) as exc:
        raise ValueError("use a split name or a start:end episode range") from exc
    total = info["total_episodes"]
    if not 0 <= begin < end <= total:
        raise ValueError(f"episode range {begin}:{end} is outside 0:{total}")
    return list(range(begin, end)), f"{begin}:{end}"


def prepare_base(work: Path, info: dict) -> Path:
    """Copy the cached SmolVLA base and rewrite its feature schema for this dataset."""
    from huggingface_hub import snapshot_download

    destination = work / "smolvla_base"
    if (destination / "config.json").is_file() and (destination / "model.safetensors").exists():
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    source = Path(snapshot_download(BASE_REPO, local_files_only=True))
    destination.mkdir()
    for item in source.iterdir():
        if item.name != "config.json":
            (destination / item.name).symlink_to(item)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    inputs = {}
    for key, feature in info["features"].items():
        if key.startswith("observation.images."):
            height, width = feature["shape"][0], feature["shape"][1]
            inputs[key] = {"type": "VISUAL", "shape": [3, height, width]}
        elif key == "observation.state":
            inputs[key] = {"type": "STATE", "shape": list(feature["shape"])}
    action = info["features"]["action"]["shape"]
    config["input_features"] = inputs
    config["output_features"] = {"action": {"type": "ACTION", "shape": list(action)}}
    config["device"] = "cuda"
    config["use_amp"] = True
    config["push_to_hub"] = False
    config["load_vlm_weights"] = True
    config["train_expert_only"] = True
    config["freeze_vision_encoder"] = True
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return destination


def train(args: argparse.Namespace) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    dataset_root = args.dataset_root.resolve()
    info = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v3.0":
        raise ValueError("expected a local LeRobot Dataset v3.0")
    episodes, span = split_episodes(info, args.episodes)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = prepare_base(output.parent, info)
    command = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--policy.path={base}",
        "--policy.device=cuda",
        "--policy.use_amp=true",
        "--policy.train_expert_only=true",
        "--policy.freeze_vision_encoder=true",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/{dataset_root.name}",
        f"--dataset.root={dataset_root}",
        f"--dataset.episodes={json.dumps(episodes)}",
        "--dataset.video_backend=torchcodec",
        f"--batch_size={args.batch_size}",
        f"--steps={args.steps}",
        f"--save_freq={args.save_freq}",
        f"--log_freq={args.log_freq}",
        f"--num_workers={args.num_workers}",
        "--eval_freq=0",
        f"--seed={args.seed}",
        f"--output_dir={output / 'train'}",
        f"--job_name={args.job_name}",
        "--wandb.enable=false",
    ]
    env = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "disabled",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}
    (output / "train_command.sh").write_text(
        shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *command]) + "\n", encoding="utf-8")
    write_json(output / "train_config.json", {
        "source_dataset": str(dataset_root), "episode_span": span, "episodes": len(episodes),
        "frames_available": info["total_frames"], "policy_base": str(base),
        "batch_size": args.batch_size, "steps": args.steps, "save_freq": args.save_freq,
        "camera_keys": [key for key in info["features"] if key.startswith("observation.images.")],
        "state_shape": info["features"]["observation.state"]["shape"],
        "action_shape": info["features"]["action"]["shape"],
    })
    log = output / "train.log"
    print(f"Training {len(episodes)} episodes with batch {args.batch_size} for {args.steps} steps. Log: {log}",
          flush=True)
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, env={**os.environ, **env}, stdout=stream, stderr=subprocess.STDOUT)
    metrics = output / "train_metrics.csv"
    export_metrics(log, metrics)
    if result.returncode:
        raise SystemExit(f"LeRobot exited with status {result.returncode}. See {log}")
    checkpoint = output / "train" / "checkpoints" / "last" / "pretrained_model"
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"expected the final checkpoint at {checkpoint}")
    stages = sorted(path.name for path in (output / "train/checkpoints").iterdir())
    write_json(output / "artifacts.json", {
        "log": log.name, "metrics": metrics.name, "command": "train_command.sh",
        "config": "train_config.json", "checkpoint": str(checkpoint.relative_to(output)),
        "checkpoints": stages,
    })
    print(json.dumps({"checkpoint": str(checkpoint), "checkpoints": stages}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a fresh run directory")
    parser.add_argument("--episodes", default="train", help="split name or start:end episode range")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--save-freq", type=int, default=4_000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--log-freq", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1125)
    parser.add_argument("--job-name", default="smolvla_litearm_action_expert")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
