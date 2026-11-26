#!/usr/bin/env python3
"""Run the config-driven operator-mask experiment.

The manifest lists cells of ``simulator x mask`` trained on the operator-present
collection.  ``train`` fills missing checkpoints, ``eval`` deploys each cell in
its operator-free scene, and ``analyze`` writes the comparison tables.  Adding a
cell to the manifest is enough to include it in a later run.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checkpoint_for(cell: dict, run: Path, prefer: str = "020000") -> Path:
    root = run / "training" / cell["name"] / "train/checkpoints"
    preferred = root / prefer / "pretrained_model"
    if (preferred / "config.json").is_file():
        return preferred
    fallback = root / "last/pretrained_model"
    if (fallback / "config.json").is_file():
        return fallback
    raise FileNotFoundError(f"no checkpoint for {cell['name']} under {root}")


def selected(cells: list[dict], only: list[str] | None) -> list[dict]:
    if not only:
        return cells
    missing = sorted(set(only) - {cell["name"] for cell in cells})
    if missing:
        raise SystemExit(f"unknown cells: {missing}")
    return [cell for cell in cells if cell["name"] in only]


def write_isaac_manifest(source_run: Path, output: Path) -> None:
    isaac = json.loads((source_run / "isaac_v3/collection.json").read_text(encoding="utf-8"))
    mujoco = json.loads((source_run / "mujoco/collection.json").read_text(encoding="utf-8"))
    document = {
        "evidence_kind": "mujoco_scripted_physics",
        "note": "Isaac test start positions evaluated in the MuJoCo operator-free scene",
        "task": isaac["task"], "fps": isaac["fps"], "image_size_wh": isaac["image_size_wh"],
        "camera": isaac["camera"], "camera_spec": isaac["camera_spec"],
        "gripper": mujoco["gripper"], "gripper_span_rad": isaac["gripper_span_rad"],
        "state_units": ["rad"] * 8, "action_units": ["rad_absolute"] * 7 + ["opening_rad"],
        "reference_contract": isaac["reference_contract"], "operator": "none",
        "splits": isaac["splits"], "episodes": isaac["episodes"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def init(args, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    if (run / "experiment.json").exists():
        raise FileExistsError(f"experiment manifest already exists: {run / 'experiment.json'}")
    if args.isaac_manifest is None:
        isaac_manifest = run / "eval/isaac_eval_manifest.json"
        if not isaac_manifest.exists():
            write_isaac_manifest(args.source_run.resolve(), isaac_manifest)
    else:
        isaac_manifest = args.isaac_manifest.resolve()
    mask = {"config": str(args.mask_config.resolve()), "strategy": args.mask_strategy,
            "joint_unit": args.mask_joint_unit}
    mujoco_deploy = {"sim": "mujoco", "collection": str(args.mujoco_collection.resolve()),
                     "episodes": args.mujoco_episodes, "operator": "none"}
    isaac_deploy = {"sim": "isaac", "collection": str(isaac_manifest),
                    "plans": str(args.isaac_plans.resolve()), "usd": str(args.usd.resolve()),
                    "episodes": args.isaac_episodes, "operator": "none"}
    cells = [
        {"name": "mujoco_hand_nomask", "sim": "mujoco",
         "train_dataset": str(run / "datasets/mujoco_hand/lerobot_v3"),
         "use_mask": False, "deploy": mujoco_deploy},
        {"name": "mujoco_hand_mask", "sim": "mujoco",
         "train_dataset": str(run / "datasets/mujoco_hand_mask/lerobot_v3"),
         "use_mask": True, "deploy": mujoco_deploy},
        {"name": "isaac_hand_nomask", "sim": "isaac",
         "train_dataset": str(run / "datasets/isaac_hand/lerobot_v3"),
         "use_mask": False, "deploy": isaac_deploy},
        {"name": "isaac_hand_mask", "sim": "isaac",
         "train_dataset": str(run / "datasets/isaac_hand_mask/lerobot_v3"),
         "use_mask": True, "deploy": isaac_deploy},
    ]
    manifest = {"name": args.name, "source_run": str(args.source_run.resolve()), "mask": mask,
                "training": {"steps": args.steps, "save_freq": args.save_freq,
                             "batch_size": args.batch_size, "num_workers": args.num_workers,
                             "seed": args.seed, "episodes": "train"},
                "cells": cells}
    save(run / "experiment.json", manifest)
    print(f"wrote {run / 'experiment.json'}", flush=True)


def train(args, run: Path, manifest: dict) -> None:
    settings = manifest["training"]
    for cell in selected(manifest["cells"], args.only):
        existing = cell.get("checkpoint")
        if existing and (Path(existing) / "config.json").is_file():
            print(f"skip {cell['name']}: checkpoint exists", flush=True)
            continue
        out = run / "training" / cell["name"]
        if out.exists():
            raise FileExistsError(f"training output already exists: {out}")
        command = [PYTHON, str(ROOT / "scripts/train_smolvla_action_expert.py"),
                   "--dataset-root", cell["train_dataset"], "--out", str(out),
                   "--episodes", settings["episodes"], "--steps", str(settings["steps"]),
                   "--save-freq", str(settings["save_freq"]), "--batch-size", str(settings["batch_size"]),
                   "--num-workers", str(settings["num_workers"]), "--seed", str(settings["seed"]),
                   "--job-name", f"smolvla_{cell['name']}"]
        log = run / "logs" / f"train_{cell['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"training {cell['name']}", flush=True)
        with log.open("x") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{cell['name']} training failed with {result.returncode}; see {log}")
        cell["checkpoint"] = str(checkpoint_for(cell, run))
        save(run / "experiment.json", manifest)


def evaluate(args, run: Path, manifest: dict) -> None:
    mask = manifest["mask"]
    for cell in selected(manifest["cells"], args.only):
        checkpoint = Path(cell.get("checkpoint") or checkpoint_for(cell, run))
        deploy = cell["deploy"]
        out = run / "eval" / cell["name"]
        if out.exists():
            raise FileExistsError(f"evaluation output already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        common = ["--checkpoint", str(checkpoint), "--collection", deploy["collection"],
                  "--episodes", deploy["episodes"], "--out", str(out)]
        if cell["use_mask"]:
            common += ["--mask-config", mask["config"], "--mask-strategy", mask["strategy"]]
        if deploy["sim"] == "mujoco":
            command = [PYTHON, str(ROOT / "scripts/eval_policy_mujoco.py"), *common,
                       "--arm-root", args.arm_root, "--operator", deploy.get("operator", "none"),
                       "--n-action-steps", str(args.n_action_steps), "--seed", str(args.seed)]
        else:
            command = [PYTHON, str(ROOT / "scripts/eval_policy_isaac.py"), *common,
                       "--plans", deploy["plans"], "--usd", deploy["usd"],
                       "--n-action-steps", str(args.n_action_steps), "--seed", str(args.seed)]
        log = run / "logs" / f"eval_{cell['name']}.log"
        print(f"evaluating {cell['name']} in the {deploy['sim']} operator-free scene", flush=True)
        with log.open("x") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{cell['name']} evaluation failed with {result.returncode}; see {log}")
        print((out / "summary.json").read_text(encoding="utf-8"), flush=True)


def analyze(args, run: Path, manifest: dict) -> None:
    report = run / "report"
    report.mkdir(parents=True, exist_ok=True)
    rows = []
    for cell in manifest["cells"]:
        summary_path = run / "eval" / cell["name"] / "summary.json"
        if not summary_path.is_file():
            continue
        summary = load(summary_path)
        rows.append({
            "cell": cell["name"], "simulator": cell["sim"],
            "algorithmic_mask": "yes" if cell["use_mask"] else "no",
            "successes": summary["successes"], "rollouts": summary["rollouts"],
            "success_rate": summary["success_rate"], "lift_m_mean": summary["lift_m_mean"],
            "place_xy_error_m_mean": summary["place_xy_error_m_mean"],
            "steps_mean": summary["steps_mean"],
        })
    if rows:
        with (report / "results_table.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save(report / "summary.json", {"experiment": manifest["name"], "results": rows})
    lines = ["| Simulator | Algorithmic mask | Success | Lift mean (mm) | Place error mean (mm) | Steps mean |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['simulator']} | {row['algorithmic_mask']} | "
                     f"{row['successes']}/{row['rollouts']} ({100 * row['success_rate']:.0f}%) | "
                     f"{1000 * row['lift_m_mean']:.1f} | {1000 * row['place_xy_error_m_mean']:.1f} | "
                     f"{row['steps_mean']:.3f} |")
    (report / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("init", "train", "eval", "analyze"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="restrict to these cell names")
    parser.add_argument("--arm-root", type=Path, default=Path("/home/yd/wl/sim/mujoco_sim_system"))
    parser.add_argument("--n-action-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1125)
    init_parser = parser.add_argument_group("init")
    init_parser.add_argument("--name", default="operator_mask_ablation")
    init_parser.add_argument("--source-run", type=Path,
                             default=ROOT / "data/runs/bulk_20261125.ly90eZgy")
    init_parser.add_argument("--mask-config", type=Path)
    init_parser.add_argument("--mask-strategy", default="operator_mask")
    init_parser.add_argument("--mask-joint-unit", choices=("rad", "deg"), default="rad")
    init_parser.add_argument("--mujoco-collection", type=Path,
                             default=ROOT / "data/runs/bulk_20261125.ly90eZgy/mujoco/collection.json")
    init_parser.add_argument("--mujoco-episodes", default="192:204")
    init_parser.add_argument("--isaac-manifest", type=Path)
    init_parser.add_argument("--isaac-plans", type=Path,
                             default=ROOT / "data/runs/bulk_20261125.ly90eZgy/isaac_plans")
    init_parser.add_argument("--usd", type=Path,
                             default=ROOT.parent / "litearm-vla-sim/isaac_usd/litearm7_pick_place.usd")
    init_parser.add_argument("--isaac-episodes", default="64:76")
    init_parser.add_argument("--steps", type=int, default=20000)
    init_parser.add_argument("--save-freq", type=int, default=4000)
    init_parser.add_argument("--batch-size", type=int, default=4)
    init_parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.mode == "init":
        if args.mask_config is None:
            parser.error("init needs --mask-config")
        init(args, run)
        return
    manifest = load(run / "experiment.json")
    if args.mode == "train":
        train(args, run, manifest)
    elif args.mode == "eval":
        evaluate(args, run, manifest)
    else:
        analyze(args, run, manifest)


if __name__ == "__main__":
    main()
