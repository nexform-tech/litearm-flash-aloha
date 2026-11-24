"""Local LeRobot v3 adapter for Flash ALOHA masking."""
from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import numpy as np

from .flash_aloha import FlashAlohaMasker, load_masking_config

LEROBOT_VERSION = "0.4.4"
AUDIT_PATH = Path("meta/occlusion_workflow.json")
LITEARM_JOINTS = tuple(f"joint{index}.pos" for index in range(1, 8))


def read_info(root: Path) -> dict:
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("expected a local LeRobot Dataset v3.0")
    return info


def camera_sizes(features: dict) -> dict[str, tuple[int, int]]:
    sizes = {}
    for key, spec in features.items():
        if spec["dtype"] == "image":
            raise ValueError(f"{key}: this workflow accepts RGB video feature columns")
        if spec["dtype"] != "video":
            continue
        shape = spec["shape"]
        video_info = spec.get("info", {})
        if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) <= 0
                or video_info.get("video.is_depth_map") or video_info.get("has_audio")):
            raise ValueError(f"{key}: expected HxWx3 RGB video without a depth or audio stream")
        sizes[key] = (shape[1], shape[0])
    if not sizes:
        raise ValueError("the dataset needs at least one RGB video feature")
    return sizes


def open_dataset(root: Path, backend: str):
    info = read_info(root)
    camera_sizes(info["features"])
    try:
        installed = version("lerobot")
    except PackageNotFoundError:
        installed = None
    if installed != LEROBOT_VERSION:
        raise ValueError(f"use lerobot=={LEROBOT_VERSION}; found {installed or 'no installation'}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    if info["total_episodes"] < 1 or type(info["fps"]) is not int or info["fps"] < 1:
        raise ValueError("expected a nonempty dataset with a positive integer FPS")
    repo_id = f"local/{root.name}"
    metadata = LeRobotDatasetMetadata(repo_id, root=root)
    if len(metadata.episodes) != info["total_episodes"]:
        raise ValueError("episode table count disagrees with meta/info.json")
    next_index = 0
    files = set()
    for episode_index, episode in enumerate(metadata.episodes):
        start, stop = episode["dataset_from_index"], episode["dataset_to_index"]
        if (episode["episode_index"] != episode_index or start != next_index
                or stop <= start or stop - start != episode["length"]):
            raise ValueError(f"invalid row range for episode {episode_index}")
        next_index = stop
        files.add(metadata.get_data_file_path(episode_index))
        files.update(metadata.get_video_file_path(episode_index, key) for key in metadata.video_keys)
    if next_index != info["total_frames"]:
        raise ValueError("episode row ranges disagree with total_frames")
    for file in files:
        if not (root / file).is_file():
            raise FileNotFoundError(f"the local dataset is missing {file}")
    dataset = LeRobotDataset(repo_id, root=root, video_backend=backend)
    if len(dataset.hf_dataset) != next_index:
        raise ValueError("local Parquet row count disagrees with metadata")
    return dataset


def fresh_output(source: Path, output: Path) -> None:
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("choose an output path separate from the source dataset")
    if output.exists():
        raise FileExistsError(f"choose a fresh output directory: {output}")


def save_json(path: Path, data) -> None:
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def save_png(path: Path, image: np.ndarray) -> None:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"failed to write {path}")


def episode_frames(dataset, episode_index: int):
    if not 0 <= episode_index < dataset.meta.total_episodes:
        raise ValueError(f"episode {episode_index} is outside the dataset")
    episode = dataset.meta.episodes[episode_index]
    start, stop = episode["dataset_from_index"], episode["dataset_to_index"]
    for frame_index, index in enumerate(range(start, stop)):
        frame = dataset[index]
        if (int(frame["episode_index"]) != episode_index
                or int(frame["frame_index"]) != frame_index or int(frame["index"]) != index):
            raise ValueError(f"source index mismatch at row {index}")
        yield frame_index, frame


def to_rgb(frame, size: tuple[int, int]) -> np.ndarray:
    pixels = np.asarray(frame)
    if pixels.shape != (3, size[1], size[0]):
        raise ValueError(f"decoded camera shape {pixels.shape} disagrees with metadata size {size}")
    return np.rint(pixels.transpose(1, 2, 0) * 255).astype(np.uint8)


class FlashTransform:
    """Share one named-state to RGB transform between data export and deployment."""

    def __init__(self, config: Path, strategy: str, sizes: dict, state_names: list[str],
                 joint_unit: str | None):
        document = load_masking_config(config)
        if strategy not in document["strategies"]:
            raise ValueError(f"strategy {strategy!r} is missing from {config}")
        operations = document["strategies"][strategy]
        setup = document.get("calibration")
        aliases = {}
        if setup is not None:
            aliases = {
                "overhead": setup["overhead_camera"]["name"],
                "wrist": next(iter(setup["arms"].values()))["wrist_camera"],
            }
        self.sizes = {}
        projected = any("project" in operation for operation in operations)
        for operation in operations:
            kind, spec = next(iter(operation.items()))
            if kind in ("zero", "blank"):
                raise ValueError(f"{kind} is an ablation; use a strategy with region/project operations")
            if kind == "project" and spec["arm"] == "other":
                continue
            camera = aliases.get(spec["camera"], spec["camera"])
            if camera not in sizes:
                raise ValueError(f"strategy camera {camera!r} is missing from the dataset")
            if kind == "project" and sizes[camera] != tuple(setup["image_size"]):
                raise ValueError(f"{camera}: projection requires the calibrated image size {setup['image_size']}")
            self.sizes[camera] = sizes[camera]
        if not self.sizes:
            raise ValueError("the strategy has no active mask operation for this single arm")
        self.joint_unit = joint_unit if projected else None
        self.joint_indices = ()
        self.state_names = tuple(state_names) if projected else ()
        if projected:
            if joint_unit not in ("rad", "deg") or setup.get("joints_per_arm", 7) != 7:
                raise ValueError("for projection provide --joint-unit rad|deg and a seven-joint model")
            if any(self.state_names.count(name) != 1 for name in LITEARM_JOINTS):
                raise ValueError(f"observation.state must name each of {LITEARM_JOINTS} once")
            self.joint_indices = tuple(self.state_names.index(name) for name in LITEARM_JOINTS)
        self.masker = FlashAlohaMasker(strategy, config, calibrate=projected)
        if projected and self.masker.arm.joints_per_arm != len(LITEARM_JOINTS):
            raise ValueError("the configured MJCF does not match the LiteArm joint count")

    def contract(self) -> dict:
        return {
            "masker": self.masker.contract(), "camera_sizes": {k: list(v) for k, v in self.sizes.items()},
            "joint_unit": self.joint_unit, "state_names": list(self.state_names),
            "fk_joint_names": list(LITEARM_JOINTS) if self.joint_indices else [],
        }

    def __call__(self, images: dict[str, np.ndarray], state) -> dict[str, np.ndarray]:
        selected = {camera: images[camera] for camera in self.sizes}
        for camera, (width, height) in self.sizes.items():
            if selected[camera].dtype != np.uint8 or selected[camera].shape != (height, width, 3):
                raise ValueError(f"{camera}: expected {width}x{height} uint8 RGB")
        joints = np.empty(0)
        if self.joint_indices:
            state = np.asarray(state, dtype=np.float64)
            if state.shape != (len(self.state_names),):
                raise ValueError("state shape disagrees with the named observation.state schema")
            joints = state[list(self.joint_indices)]
            if not np.isfinite(joints).all():
                raise ValueError("projection requires finite joint positions")
            if self.joint_unit == "deg":
                joints = np.deg2rad(joints)
        masked, _ = self.masker.mask(selected, joints)
        return {**images, **masked}


def preview_flash(dataset, transform: FlashTransform, episode: int, output: Path) -> dict:
    fresh_output(dataset.root, output)
    output.mkdir(parents=True)
    for key in transform.sizes:
        (output / key).mkdir()
    rows = []
    for index, frame in episode_frames(dataset, episode):
        images = {key: to_rgb(frame[key], size) for key, size in transform.sizes.items()}
        masked = transform(images, frame.get("observation.state"))
        changed = {}
        for key, rgb in images.items():
            save_png(output / key / f"{index:08d}.png", np.concatenate((rgb, masked[key]), axis=1))
            changed[key] = float(np.any(rgb != masked[key], axis=2).mean())
        rows.append({"index": index, "changed_fraction": changed})
    audit = {"episode_index": episode, "contract": transform.contract(), "frames": rows}
    save_json(output / "preview.json", audit)
    return {"episode_index": episode, "frames": len(rows), "output": str(output)}


def export_dataset(dataset, output: Path, edit, provenance: dict) -> dict:
    """Write a fresh native dataset, reusing LeRobot's video and stats writer."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import DEFAULT_FEATURES, write_info

    fresh_output(dataset.root, output)
    if "subtask_index" in dataset.features:
        raise ValueError("this writer supports task text; datasets with subtask metadata need a separate adapter")
    sizes = camera_sizes(dataset.features)
    features = {
        key: {name: value for name, value in spec.items() if key not in sizes or name != "info"}
        for key, spec in dataset.features.items() if key not in DEFAULT_FEATURES
    }
    writer = LeRobotDataset.create(
        f"local/{output.name}", dataset.fps, features, root=output,
        robot_type=dataset.meta.robot_type, vcodec="h264", encoder_threads=2,
    )
    changed_frames = dict.fromkeys(sizes, 0)
    try:
        for episode_index in range(dataset.meta.total_episodes):
            for index, frame in episode_frames(dataset, episode_index):
                timestamp = float(frame["timestamp"])
                if timestamp != float(np.float32(index / dataset.fps)):
                    raise ValueError(f"episode {episode_index}, frame {index}: timestamp differs from the FPS grid")
                rgb = {key: to_rgb(frame[key], size) for key, size in sizes.items()}
                edited = edit(episode_index, index, frame, rgb)
                for key in sizes:
                    changed_frames[key] += int(not np.array_equal(edited[key], rgb[key]))
                values = {key: frame[key] for key in features if key not in sizes}
                writer.add_frame({**values, **edited, "task": frame["task"]})
            writer.save_episode(parallel_encoding=False)
    finally:
        writer.finalize()
    if not any(changed_frames.values()):
        raise ValueError("the run changed no RGB pixels; inspect the camera, mask, and review before training")
    writer.meta.info["splits"] = dataset.meta.info["splits"]
    write_info(writer.meta.info, output)
    audit = {
        **provenance, "source_root": str(dataset.root), "source_video_backend": dataset.video_backend,
        "output_root": str(output), "repo_id": writer.repo_id,
        "fps": writer.fps, "episode_count": writer.meta.total_episodes,
        "frame_count": writer.meta.total_frames, "rgb_changed_frames_before_encoding": changed_frames,
    }
    save_json(output / AUDIT_PATH, audit)
    return audit
