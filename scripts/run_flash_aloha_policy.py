#!/usr/bin/env python
"""Mechanism check for Flash ALOHA masking on the controlled synthetic scene.

The paper's Table I compares a policy trained on (a) raw operator-present video,
(b) analytically masked video, and (c) inpainted video, then evaluated without
the operator.  The LiteArm assets support the mask-quality half of that table;
this script runs the other half on the repository's 2-D diagnostic, where a
policy can exploit the demonstrator's side as a shortcut.

The 2-D analog of the upstream overhead wrist rectangle is ``mask_hand_band``
(hand + forearm strip that follows the end effector).  ``mask_full`` adds the
fixed torso strips that the upstream ``left_right_overhead`` strategy uses;
that shows the cost of the body outside the projected polygon.  ``inpaint_bg``
is the background-reference inpainting baseline.  This is a mechanism check,
not an ACT benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from occlusion_masking.data import generate_episodes  # noqa: E402
from occlusion_masking.experiments import (  # noqa: E402
    evaluate_with_saliency, train_condition, transform_for,
)
from occlusion_masking.synth import SynthConfig  # noqa: E402

CONDITIONS = ("raw", "mask_hand_band", "mask_full", "inpaint_bg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--val", type=int, default=300)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true",
                        help="re-render the figure from flash_aloha_policy.json")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot_results(args.out / "flash_aloha_policy.json",
                     args.out / "policy_diagnostic.png")
        return
    cfg = SynthConfig(seed=args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} train={args.train} epochs={args.epochs}", flush=True)

    train = generate_episodes(cfg, args.train, 1_000, True, progress=True)
    val = generate_episodes(cfg, args.val, 2_000, True)
    test_operator = generate_episodes(cfg, args.test, 3_000, True)
    test_clean = generate_episodes(cfg, args.test, 3_000, False)

    results = {
        "meta": {
            "scene": "synthetic 2-D single-arm diagnostic (not a robot benchmark)",
            "mask_mapping": {
                "raw": "no mask",
                "mask_hand_band": "Flash ALOHA overhead wrist rectangle analog",
                "mask_full": "mask_hand_band + upstream fixed torso columns",
                "inpaint_bg": "background-reference inpainting baseline",
            },
            "train": args.train, "val": args.val, "test": args.test,
            "epochs": args.epochs, "seed": args.seed, "device": str(device),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "policy": {},
    }
    start = time.time()
    for name in CONDITIONS:
        print(f"=== {name} ===", flush=True)
        model, history = train_condition(name, cfg, train, val, device,
                                         epochs=args.epochs, batch_size=64,
                                         seed=args.seed)
        transform = transform_for(name, cfg)
        metrics = {
            "clean": evaluate_with_saliency(model, test_clean, transform, cfg, device),
            "operator_present": evaluate_with_saliency(model, test_operator,
                                                       transform, cfg, device),
            "history": history,
        }
        metrics["gap_success"] = (metrics["operator_present"]["success"]
                                  - metrics["clean"]["success"])
        results["policy"][name] = metrics
        torch.save(model.state_dict(), args.out / f"{name}.pt")
        with (args.out / "flash_aloha_policy.json").open("w") as stream:
            json.dump(results, stream, indent=2, default=float)
        print(f"  clean={metrics['clean']['success']:.3f} "
              f"operator={metrics['operator_present']['success']:.3f} "
              f"gap={metrics['gap_success']:+.3f} "
              f"saliency={metrics['operator_present']['saliency_operator']:.3f}",
              flush=True)
    results["meta"]["seconds"] = time.time() - start
    with (args.out / "flash_aloha_policy.json").open("w") as stream:
        json.dump(results, stream, indent=2, default=float)
    plot_results(args.out / "flash_aloha_policy.json",
                 args.out / "policy_diagnostic.png")
    print(f"done in {time.time() - start:.1f}s", flush=True)


def plot_results(path: Path, figure_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    results = json.loads(path.read_text())
    names = list(results["policy"])
    clean = [results["policy"][name]["clean"]["success"] for name in names]
    operator = [results["policy"][name]["operator_present"]["success"]
                for name in names]
    x = np.arange(len(names))
    fig, axis = plt.subplots(figsize=(8, 4.2))
    axis.bar(x - 0.2, clean, 0.4, label="no operator (deployment)",
             color="#2ca02c")
    axis.bar(x + 0.2, operator, 0.4, label="operator present (training)",
             color="#1f77b4")
    axis.set_xticks(x, names, rotation=15)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("success rate")
    axis.set_title("Flash ALOHA mask mechanism check on the synthetic 2-D scene")
    axis.legend(frameon=False, ncol=2, loc="upper center",
                bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
