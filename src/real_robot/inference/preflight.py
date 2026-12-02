"""Bind a checkpoint to its observable training and masking contracts."""

import json
from dataclasses import dataclass
from pathlib import Path

from masking import FlashTransform
from shared.lerobot import AUDIT_PATH, read_info
from ..collection.schema import validate_dataset_features
from ..config import CHANNELS, HEIGHT, IMAGE_KEYS, WIDTH, Profile, dataset_contract


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def raw_manifest(root: Path, task: str) -> dict:
    local = root / "meta/real_robot_collection.json"
    if not local.is_file():
        local = root.parent / "collection.json"
    if not local.is_file():
        raise ValueError(f"missing the recorded robot contract for {root}")
    manifest = _json(local)
    expected = dataset_contract(task)
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"training or observation collection {key} differs from the real-robot contract")
    if manifest.get("source_backend") not in ("real_robot", "synthetic"):
        raise ValueError("expected a real collection or a declared synthetic dry-run source")
    if not manifest.get("action_source"):
        raise ValueError("the training collection must state the observed action source")
    validate_dataset_features(read_info(root))
    return manifest


@dataclass(frozen=True)
class VerifiedPolicy:
    training_root: Path
    raw_root: Path
    manifest: dict
    mask: FlashTransform | None


def verify_checkpoint(checkpoint: Path, profile: Profile, *, mask_config: Path | None = None,
                      mask_strategy: str | None = None, require_live: bool = False) -> VerifiedPolicy:
    train = _json(checkpoint / "train_config.json")
    location = (train.get("dataset") or {}).get("root")
    if not location:
        raise ValueError("checkpoint train_config.json must identify the local training dataset")
    training_root = Path(location).expanduser()
    if not training_root.is_absolute():
        training_root = checkpoint / training_root
    training_root = training_root.resolve()
    validate_dataset_features(read_info(training_root))
    last_source = training_root
    # The ACT runner can materialize a split under the run directory. Its sidecar
    # identifies the original dataset and binds it to the recorded training root.
    for candidate in checkpoint.parents[:4]:
        sidecar = candidate / "training_data.json"
        if sidecar.is_file():
            selection = _json(sidecar)
            if Path(selection["root"]).resolve() == training_root:
                last_source = Path(selection["source_dataset"]).resolve()
                break
    audit = last_source / AUDIT_PATH
    saved_mask = None
    if audit.is_file():
        export = _json(audit)
        saved_mask = export.get("flash_contract")
        if not saved_mask:
            raise ValueError("derived training data must identify the Flash ALOHA mask contract")
        last_source = Path(export["source_root"]).resolve()
    manifest = raw_manifest(last_source, profile.task)
    calibration = manifest.get("gripper_calibration_sha256")
    if require_live:
        if manifest["source_backend"] != "real_robot":
            raise ValueError("motion requires a checkpoint traced to real-robot training data")
        if calibration != profile.calibration_hash():
            raise ValueError("training and deployment LiteGrip calibration hashes differ")
    if bool(mask_config) != bool(mask_strategy) or bool(mask_config) != bool(saved_mask):
        raise ValueError("provide both mask options exactly when the training data was masked")
    transform = None
    if saved_mask is not None:
        transform = FlashTransform(mask_config, mask_strategy, dict.fromkeys(IMAGE_KEYS, (WIDTH, HEIGHT)),
                                   list(CHANNELS), "rad")
        if transform.contract() != saved_mask:
            raise ValueError("inference Flash ALOHA mask differs from the training export contract")

    config = _json(checkpoint / "config.json")
    if config["type"] not in ("act", "smolvla"):
        raise ValueError("real-robot inference supports ACT and SmolVLA checkpoints")
    inputs, outputs = config["input_features"], config["output_features"]
    if [inputs[key]["shape"] for key in IMAGE_KEYS] != [[3, HEIGHT, WIDTH]] * 2:
        raise ValueError("checkpoint needs native front and wrist camera inputs")
    if set(inputs) != {"observation.state", *IMAGE_KEYS} or set(outputs) != {"action"}:
        raise ValueError("checkpoint inputs/outputs do not match the physical robot observation")
    if inputs["observation.state"]["shape"] != [len(CHANNELS)] or outputs["action"]["shape"] != [len(CHANNELS)]:
        raise ValueError("checkpoint must consume and predict eight channels")
    if config.get("temporal_ensemble_coeff") is not None:
        raise ValueError("explicit synchronous chunk execution requires ACT temporal ensembling disabled")
    return VerifiedPolicy(training_root, last_source, manifest, transform)
