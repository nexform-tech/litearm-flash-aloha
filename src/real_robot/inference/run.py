"""Check, dry-run, or explicitly execute one local LiteArm policy."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np

from shared.deployment_trace import TraceRecorder, write_json
from shared.lerobot import open_dataset, to_rgb
from shared.policy import load_policy, predict_action_chunk
from ..config import CAMERAS, CHANNELS, FPS, GRIPPER_MODE, HEIGHT, IMAGE_KEYS, WIDTH, Profile, positive
from ..control.device import active_device
from ..control.motion import MotionSession
from .preflight import VerifiedPolicy, raw_manifest, verify_checkpoint


def predict(bundle, verified: VerifiedPolicy, state: np.ndarray, images: dict) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (len(CHANNELS),) or not np.isfinite(state).all():
        raise ValueError("observation.state must contain eight finite values")
    if verified.mask is not None:
        images = verified.mask(images, state)
    actions = predict_action_chunk(bundle, {"observation.state": state, **images},
                                   verified.manifest["task"], len(CHANNELS))
    if not np.isfinite(actions).all():
        raise ValueError("policy returned non-finite action values")
    return actions


def recorded_observation(root: Path, index: int, verified: VerifiedPolicy, video_backend: str):
    if (root / "meta/occlusion_workflow.json").is_file():
        raise ValueError("provide raw observations so inference applies the mask once")
    origin = raw_manifest(root, verified.manifest["task"])
    if origin.get("gripper_calibration_sha256") != verified.manifest.get("gripper_calibration_sha256"):
        raise ValueError("recorded observation gripper calibration differs from training")
    dataset = open_dataset(root, video_backend)
    if not 0 <= index < len(dataset):
        raise ValueError("frame index is outside the local observations")
    frame = dataset[index]
    if frame["task"] != verified.manifest["task"]:
        raise ValueError("recorded frame task differs from training")
    return np.asarray(frame["observation.state"]), {key: to_rgb(frame[key], (WIDTH, HEIGHT)) for key in IMAGE_KEYS}


def reset(bundle) -> None:
    _, policy, pre, post, _ = bundle
    policy.reset()
    pre.reset()
    post.reset()


def execute(args, profile: Profile, verified: VerifiedPolicy, bundle, report: dict) -> dict:
    limits = profile.require_motion()
    seconds = positive(args.seconds, "seconds")
    if args.steps < 1 or not 1 <= args.actions_per_query <= bundle[0].chunk_size:
        raise ValueError("step budget and actions-per-query must fit the local policy")
    # Warm the model and processors on the checkpoint's raw data before opening hardware.
    predict(bundle, verified, *recorded_observation(verified.raw_root, 0, verified, args.video_backend))
    reset(bundle)
    args.out.mkdir(parents=True, exist_ok=False)
    calibration = verified.manifest["gripper_calibration_sha256"]
    report.update(mode="live", accepted_targets=0, task_outcome="unscored",
                  stop_reason="step_budget", gripper_execution=GRIPPER_MODE, query_ms=[],
                  gripper_calibration_sha256=calibration)
    episode_id = "episode_0000"
    try:
        with TraceRecorder(args.out / "timeline", {
            "source_backend": "real_robot", "mode": "sync", "fps": FPS,
            "channels": [{"name": name, "state_unit": "rad", "action_unit": "rad"} for name in CHANNELS],
        }) as trace:
            trace.record("episode_started", episode_id=episode_id, task=profile.task)
            try:
                with MotionSession(lambda cancelled: active_device(profile, cancelled, approved_calibration=calibration),
                                   limits, max_seconds=seconds) as session:
                    while report["accepted_targets"] < args.steps:
                        observation = session.observe()
                        request = f"query_{len(report['query_ms']):05d}"
                        query_started = monotonic()
                        trace.record("observation", episode_id=episode_id, observation_id=request)
                        trace.record("inference_started", episode_id=episode_id, request_id=request,
                                     observation_id=request, mode="local")
                        actions = predict(bundle, verified, observation.state,
                                          dict(zip(IMAGE_KEYS, (observation.images[name] for name in CAMERAS), strict=True)))
                        report["query_ms"].append(1000 * (monotonic() - query_started))
                        trace.record("inference_finished", episode_id=episode_id, request_id=request, status="ok",
                                     server_inference_ns=round(1_000_000 * report["query_ms"][-1]))
                        remaining = args.steps - report["accepted_targets"]
                        for target in actions[:min(remaining, args.actions_per_query)]:
                            accepted, measured = session.send(target, observation_time=observation.oldest_time)
                            step = report["accepted_targets"]
                            report["accepted_targets"] += 1
                            trace.record("command_dispatched", episode_id=episode_id, command_id=f"cmd_{step:05d}",
                                         control_step=step, values=accepted.tolist(),
                                         measured_before_target=measured.state.tolist(),
                                         state_sample_times_s=list(measured.state_times),
                                         image_host_times_s=measured.image_times)
            except BaseException as exc:
                report["stop_reason"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else str(exc)
                trace.record("control_fault", episode_id=episode_id, reason=report["stop_reason"])
                raise
            finally:
                trace.record("episode_ended", episode_id=episode_id, stop_reason=report["stop_reason"])
    finally:
        write_json(args.out / "result.json", report)
    return report


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="validate the checkpoint, data provenance and mask")
    dry = commands.add_parser("dry-run", help="predict a chunk on one raw recorded frame without hardware")
    live = commands.add_parser("execute", help="run a bounded closed loop with the physical motion gate")
    for command in (check, dry, live):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--mask-config", type=Path)
        command.add_argument("--mask-strategy")
    for command in (dry, live):
        command.add_argument("--device", default="cpu")
        command.add_argument("--video-backend", default="pyav", choices=("pyav", "torchcodec"))
        command.add_argument("--out", type=Path, required=True, help="fresh run directory")
    dry.add_argument("--observations", type=Path, help="raw local data, defaults to the checkpoint's source")
    dry.add_argument("--frame", type=int, default=0)
    live.add_argument("--steps", type=int, required=True)
    live.add_argument("--seconds", type=float, required=True)
    live.add_argument("--actions-per-query", type=int, default=1)
    live.add_argument("--confirm-motion", action="store_true")
    args = parser.parse_args()
    is_live = args.command == "execute"
    if is_live and not args.confirm_motion:
        parser.error("execute requires --confirm-motion")
    try:
        profile = Profile.load(args.config)
        checkpoint = args.checkpoint.resolve(strict=True)
        verified = verify_checkpoint(checkpoint, profile, mask_config=args.mask_config,
                                     mask_strategy=args.mask_strategy, require_live=is_live)
        report = {"mode": args.command, "checkpoint": str(checkpoint), "task": profile.task,
                  "source_backend": verified.manifest["source_backend"],
                  "training_dataset": str(verified.training_root), "action_source": verified.manifest["action_source"],
                  "mask_contract": verified.mask.contract() if verified.mask is not None else None}
        if args.command != "check":
            bundle = load_policy(checkpoint, args.device)
            reset(bundle)
            if is_live:
                report = execute(args, profile, verified, bundle, report)
            else:
                root = (args.observations or verified.raw_root).resolve()
                state, images = recorded_observation(root, args.frame, verified, args.video_backend)
                started = monotonic()
                actions = predict(bundle, verified, state, images)
                report.update(observations=str(root), frame=args.frame, predicted_shape=list(actions.shape),
                              query_ms=1000 * (monotonic() - started), actions=actions.tolist(), accepted_targets=0)
                args.out.mkdir(parents=True, exist_ok=False)
                write_json(args.out / "result.json", report)
    except (OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
