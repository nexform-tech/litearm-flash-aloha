#!/usr/bin/env python3
"""Start the policy server and run the Isaac Sim operator-free evaluation."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from shared._paths import ROOT

ISAAC_PYTHON = Path.home() / "isaacsim/python.sh"
USD = ROOT.parent / "litearm-vla-sim/isaac_usd/litearm7_pick_place.usd"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True,
                        help="Isaac evaluation manifest with operator 'none'")
    parser.add_argument("--plans", type=Path,
                        default=ROOT / "data/runs/bulk_20261125.ly90eZgy/isaac_plans")
    parser.add_argument("--usd", type=Path, default=USD)
    parser.add_argument("--episodes", required=True, help="start:end episode range")
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--port", type=int, default=8775)
    parser.add_argument("--n-action-steps", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=240, help="maximum steps per episode")
    parser.add_argument("--seed", type=int, default=1125)
    parser.add_argument("--mask-config", type=Path)
    parser.add_argument("--mask-strategy")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--usd-python", type=Path, default=ISAAC_PYTHON)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.out.exists():
        raise FileExistsError(f"choose a fresh output directory: {args.out}")
    args.out.mkdir(parents=True)
    server_command = [sys.executable, "-u", str(ROOT / "scripts/serve_policy_tcp.py"),
                      "--checkpoint", str(args.checkpoint.resolve()),
                      "--port", str(args.port), "--image-size", "640x480"]
    if args.device:
        server_command += ["--device", args.device]
    if args.mask_config is not None:
        server_command += ["--mask-config", str(args.mask_config.resolve()),
                           "--mask-strategy", args.mask_strategy]
    server_log = (args.out / "policy_server.log").open("w")
    server = subprocess.Popen(server_command, stdout=subprocess.PIPE, stderr=server_log, text=True)
    try:
        import select
        import time as _time

        deadline = _time.monotonic() + 180
        ready = None
        while _time.monotonic() < deadline:
            if not select.select([server.stdout], [], [], max(0.1, deadline - _time.monotonic()))[0]:
                break
            line = server.stdout.readline().strip()
            if line.startswith("READY "):
                ready = line[len("READY "):]
                break
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError(f"policy server did not start; see {args.out / 'policy_server.log'}")
        (args.out / "policy_server.json").write_text(ready + "\n")
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        command = [str(args.usd_python), "--no-ros-env", "-m",
                   "simulation.inference.isaac_worker",
                   "--usd", str(args.usd), "--plans", str(args.plans),
                   "--collection", str(args.collection.resolve()),
                   "--episodes", args.episodes, "--out", str(args.out),
                   "--port", str(args.port), "--n-action-steps", str(args.n_action_steps),
                   "--max-steps", str(args.max_steps),
                   "--seed", str(args.seed)]
        log = (args.out / "isaac_eval.log").open("w")
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        if result.returncode:
            raise SystemExit(f"Isaac evaluation failed with {result.returncode}. See {args.out / 'isaac_eval.log'}")
    finally:
        server.terminate()
        server.wait(timeout=30)
        server_log.close()
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["mask"] = json.loads((args.out / "policy_server.json").read_text(encoding="utf-8")).get("mask")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
