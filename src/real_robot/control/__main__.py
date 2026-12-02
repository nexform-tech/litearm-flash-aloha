"""Validate a profile, probe disabled devices, or run a bounded single-joint jog."""

import argparse
import json
import math
from pathlib import Path

from ..config import FPS, JOINTS, Profile, positive
from .device import active_device, probe
from .motion import MotionSession, checked_target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="validate the JSON without device I/O")
    readonly = commands.add_parser("probe", help="read disabled devices and host camera timestamps")
    jog = commands.add_parser("jog", help="run one joint jog with the physical motion gate")
    for command in (check, readonly, jog):
        command.add_argument("--config", type=Path, required=True)
    jog.add_argument("--joint", type=int, choices=range(1, len(JOINTS) + 1), required=True)
    jog.add_argument("--delta-rad", type=float, required=True)
    jog.add_argument("--seconds", type=float, required=True)
    jog.add_argument("--confirm-motion", action="store_true")
    args = parser.parse_args()
    try:
        profile = Profile.load(args.config)
        if args.command == "check":
            result = {"mode": "offline", "task": profile.task, "fps": FPS,
                      "motion_limits_configured": profile.motion is not None}
        elif args.command == "probe":
            result = probe(profile)
        else:
            if not args.confirm_motion:
                parser.error("jog requires --confirm-motion")
            limits = profile.require_motion()
            seconds = positive(args.seconds, "seconds")
            if not math.isfinite(args.delta_rad) or not 0 < abs(args.delta_rad) <= limits.max_target_delta_rad:
                raise ValueError("delta-rad must be nonzero and within max_target_delta_rad")
            steps = max(1, int(seconds * FPS))
            with MotionSession(lambda cancelled: active_device(profile, cancelled), limits,
                               max_seconds=seconds + limits.command_timeout_s) as session:
                initial = session.observe()
                target = initial.state[:len(JOINTS)].copy()
                target[args.joint - 1] += args.delta_rad
                checked_target(target, initial.state, None, limits, 0.0)
                for _ in range(steps):
                    observation = session.observe()
                    session.send(target, observation_time=observation.oldest_time)
                final = session.observe()
            result = {"mode": "jog", "accepted_targets": steps, "joint": args.joint,
                      "initial_rad": initial.state[args.joint - 1], "target_rad": target[args.joint - 1],
                      "last_measured_rad": final.state[args.joint - 1]}
    except (OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
