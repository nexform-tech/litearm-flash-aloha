"""Record one LeRobot v3 episode from an existing local demonstration stream."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np

from shared._paths import ROOT
from shared.deployment_trace import write_json
from shared.lerobot import open_dataset
from shared.video import verify_videos
from ..config import CAMERAS, CHANNELS, FPS, HEIGHT, IMAGE_KEYS, WIDTH, Profile, dataset_contract, positive
from ..control.cameras import camera_configs, read_cameras
from .schema import validate_dataset_features


def record_episode(profile: Profile, run: Path, *, seconds: float, port: int, arm_id: str) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.processor import make_default_processors
    from lerobot.scripts.lerobot_record import record_loop
    from litearm_lerobot.record.metadata import ACTION_SOURCE
    from litearm_lerobot.record.mirror_robot import LiteArmTeleopMirrorRobot, LiteArmTeleopMirrorRobotConfig
    from litearm_lerobot.record.model import RecordingAbort
    from litearm_lerobot.record.preflight import preflight_recording
    from litearm_lerobot.record.session import build_dataset_features
    from litearm_lerobot.record.teleoperator import LiteArmTeleopAction, LiteArmTeleopActionConfig

    profile.require_cameras()
    calibration_sha = profile.calibration_hash()
    seconds = positive(seconds, "seconds")
    frames = []

    class TimedMirror(LiteArmTeleopMirrorRobot):
        def get_observation(self):
            frame = self.source.begin_observation()
            state = frame.observation_dict()
            try:
                images, camera_times = read_cameras(self.cameras)
                arm_time = frame.t_local - frame.tick_age_ms / 1_000
                grip_time = frame.t_local - frame.grip_age_ms / 1_000
                profile.timing.check(monotonic(), (arm_time, grip_time), tuple(camera_times.values()))
            except RuntimeError as exc:
                raise RecordingAbort(str(exc)) from exc
            self.capture = {
                "frame_index": len(frames), "sequence": frame.seq, "sampled_at_s": monotonic(),
                "arm_sample_s": arm_time, "gripper_sample_s": grip_time, "camera_host_s": camera_times,
                "state": [state[key] for key in CHANNELS],
            }
            return {**state, **images}

        def send_action(self, action):
            accepted = super().send_action(action)
            frames.append({**self.capture, "action": [accepted[key] for key in CHANNELS]})
            return accepted

    run.mkdir(parents=True, exist_ok=False)
    root = run / "lerobot_v3"
    source_options = dict(record_host="127.0.0.1", record_port=port, arm_id=arm_id,
                          session_id=f"flash-aloha-{run.name}", assume_same_clock=True,
                          stale_s=profile.timing.state_max_age_s,
                          max_tick_age_ms=1_000 * profile.timing.state_max_age_s,
                          max_grip_age_ms=1_000 * profile.timing.state_max_age_s)
    try:
        robot = TimedMirror(LiteArmTeleopMirrorRobotConfig(cameras=camera_configs(profile), **source_options))
        teleop = LiteArmTeleopAction(LiteArmTeleopActionConfig(**source_options))
        with ExitStack() as stack:
            stack.callback(robot.disconnect)
            robot.connect()
            stack.callback(teleop.disconnect)
            teleop.connect()
            source_info = preflight_recording(robot, teleop, require_info=True)
            if (source_info or {}).get("gripper", {}).get("calibration_sha256") != calibration_sha:
                raise ValueError("the demonstration gripper calibration differs from the local profile")
            dataset = LeRobotDataset.create(
                f"local/{run.name}", FPS, build_dataset_features(robot, True), root=root,
                robot_type=robot.name, streaming_encoding=True, vcodec="h264", encoder_threads=2,
            )
            stack.callback(dataset.finalize)
            action_processor, robot_processor, observation_processor = make_default_processors()
            record_loop(robot, {"exit_early": False}, FPS, action_processor, robot_processor, observation_processor,
                        dataset=dataset, teleop=teleop, control_time_s=seconds, single_task=profile.task)
            if not frames or len(frames) != dataset.episode_buffer["size"]:
                raise RuntimeError("no complete episode with equally many timing rows and data frames")
            dataset.save_episode()
        with (run / "frames.jsonl").open("x", encoding="utf-8") as stream:
            for frame in frames:
                stream.write(json.dumps(frame, allow_nan=False) + "\n")
        validation = verify_run(run)
        manifest = {
            **dataset_contract(profile.task), "source_backend": "real_robot", "dataset": "lerobot_v3",
            "repo_id": dataset.repo_id, "action_source": ACTION_SOURCE,
            "gripper_calibration_sha256": calibration_sha, "source_stats": robot.source.stats(),
            "timing_clock": "host_monotonic_seconds", "frame_timing": "frames.jsonl", **validation,
        }
        write_json(root / "meta/real_robot_collection.json", manifest)
        write_json(run / "collection.json", manifest)
    except BaseException as exc:
        write_json(run / "recording_failure.json", {"complete": False, "observed_frames": len(frames),
                                                      "reason": str(exc) or type(exc).__name__})
        raise
    return manifest


def verify_run(run: Path) -> dict:
    dataset = open_dataset(run / "lerobot_v3", "pyav")
    validate_dataset_features(dataset.meta.info)
    rows = [json.loads(line) for line in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    if dataset.meta.total_episodes != 1 or len(rows) != len(dataset):
        raise ValueError("each real recording run must contain one episode and one timing row per frame")
    values = dataset.hf_dataset.with_format(None)
    for index, (row, frame) in enumerate(zip(rows, values, strict=True)):
        stamps = (row["sampled_at_s"], row["arm_sample_s"], row["gripper_sample_s"], *row["camera_host_s"].values())
        if row["frame_index"] != index or frame["frame_index"] != index or not np.isfinite(stamps).all():
            raise ValueError(f"frame {index}: invalid index or time")
        for key, expected in (("observation.state", row["state"]), ("action", row["action"])):
            if not np.isfinite(expected).all() or not np.array_equal(frame[key], np.asarray(expected, dtype=np.float32)):
                raise ValueError(f"frame {index}: {key} differs from the recorded source")
    sample_times = np.array([row["sampled_at_s"] for row in rows])
    if np.any(np.diff(sample_times) <= 0):
        raise ValueError("host sampling time must increase across an episode")
    spreads = [np.ptp([row["arm_sample_s"], row["gripper_sample_s"], *row["camera_host_s"].values()]) for row in rows]
    return {"episodes": 1, "frames": len(rows), "max_host_skew_s": float(max(spreads)),
            "duplicate_camera_frames": {name: sum(a["camera_host_s"][name] == b["camera_host_s"][name]
                                                 for a, b in zip(rows, rows[1:])) for name in CAMERAS},
            "video": verify_videos(dataset, WIDTH, HEIGHT, camera_keys=IMAGE_KEYS)}


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="read a local demonstration source and two cameras")
    record.add_argument("--config", type=Path, required=True)
    record.add_argument("--out", type=Path, required=True, help=f"fresh run path, for example {ROOT / 'data/real_robot'}")
    record.add_argument("--seconds", type=float, required=True)
    record.add_argument("--port", type=int, default=17449, choices=range(1, 65536), metavar="PORT")
    record.add_argument("--arm-id", default="armA")
    validate = commands.add_parser("verify", help="read back one finalized recording without devices")
    validate.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = (record_episode(Profile.load(args.config), args.out.resolve(), seconds=args.seconds,
                                 port=args.port, arm_id=args.arm_id) if args.command == "record"
                  else verify_run(args.run.resolve()))
    except (OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
