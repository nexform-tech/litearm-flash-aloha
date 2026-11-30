#!/usr/bin/env python3
"""Export an operator-free Isaac capture into Dataset v3.0 and audit the pairing.

The clean capture is produced by :file:`isaac/collect_flash_aloha.py --clean`,
which hides the operator proxy while recording the two RTX cameras.  This tool
checks that every accepted trajectory is byte-identical to the archived
operator-present capture, exports the native dataset, and writes the masking
audit next to it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from occlusion_masking.collection.verify import export_isaac  # noqa: E402

TRACE_KEYS = ("state", "action", "phase", "object_pose", "tool_pose", "jaw_contact")


def save_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def check_pairing(clean_raw: Path, archive_raw: Path) -> list[dict]:
    manifest = json.loads((clean_raw / "recording.json").read_text(encoding="utf-8"))
    records = []
    for record in manifest["episodes"]:
        source = record["source"]
        clean = np.load(clean_raw / source / "trajectory.npz")
        archived = np.load(archive_raw / source / "trajectory.npz")
        for key in TRACE_KEYS:
            if key not in archived or key not in clean:
                raise KeyError(f"{source}: missing {key} in one of the traces")
            if not np.array_equal(clean[key], archived[key]):
                raise ValueError(f"{source}: clean capture disagrees with the archive on {key}")
        records.append({"source": source, "frames": int(len(clean["state"])),
                        "state_action_identical": True})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-raw", type=Path, required=True)
    parser.add_argument("--archive-raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a fresh dataset directory")
    args = parser.parse_args()
    clean_raw = args.clean_raw.resolve()
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(f"choose a fresh output directory: {output}")
    pairing = check_pairing(clean_raw, args.archive_raw.resolve())
    export_isaac(clean_raw, output)
    collection_path = output / "collection.json"
    collection = json.loads(collection_path.read_text(encoding="utf-8"))
    collection["operator"] = "none"
    collection["operator_removed"] = True
    collection["masking_method"] = "operator proxy hidden during RTX capture"
    collection["hand_profile"] = None
    collection["pairing"] = {
        "archive_raw": str(args.archive_raw.resolve()),
        "accepted_episodes": len(pairing), "identical_traces": pairing,
    }
    collection_path.write_text(json.dumps(collection, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    audit = {
        "method": collection["masking_method"],
        "source_dataset": str((args.archive_raw.parent / "isaac_v3/lerobot_v3").resolve()),
        "edited_rgb_frames": collection["total_frames"],
        "camera_keys": ["observation.images.front", "observation.images.wrist"],
        "mask_contract": {"train": "operator hidden", "deployment": "operator hidden"},
        "operator_geometry": "procedural articulated skin proxy",
        "pairing_verified": True,
        "accepted_episodes": len(pairing),
    }
    save_json(output / "lerobot_v3/meta/masking.json", audit)
    save_json(output / "lerobot_v3/meta/occlusion_workflow.json", audit)
    print(json.dumps({"dataset": str(output / "lerobot_v3"), "episodes": len(collection["episodes"]),
                      "frames": collection["total_frames"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
