English | [简体中文](real-robot.zh-CN.md)

Use this guide to record demonstrations and evaluate ACT or SmolVLA on a
single LiteArm with LiteGrip and `front` and `wrist` USB cameras. Start with a
local profile and recorded-observation checks before moving the robot.

## 1. Prepare the environment

From the checkout root, activate the project Python 3.10 environment on Ubuntu
22.04. Install LeRobot `0.4.4` and `litearm-python` `2.1.0` through the project
extras. Install `litearm-lerobot` from your authorized checkout. The `teleop`
extra supplies the loopback transport for recording. The adapter's dependency
metadata pins the LiteGrip SDK revision. The source integration uses the
adapter at commit `faa1a80`, including its controlled-stop implementation.

```bash
source .venv/bin/activate
python -m pip install -e '.[hardware,lerobot]'
python -m pip install -e "${LITEARM_LEROBOT_ROOT:?set the adapter checkout path}[teleop]"
python -c 'from importlib.metadata import version; print(version("litearm-python"), version("lerobot"))'
```

Create a local profile from `configs/real_robot.example.json`. Use stable USB CDC
and V4L device paths, the existing SocketCAN interface and both motor IDs, and an
explicit LiteGrip calibration file for that motor and direction. Calibration paths
are relative to the profile or absolute. The operator's account needs permission
to open the serial and camera devices and access the configured CAN interface.
Recording also needs the existing demonstration service on the same host.

```bash
cp -n configs/real_robot.example.json configs/real_robot.local.json
PROFILE=configs/real_robot.local.json
python -m real_robot.control check --config "$PROFILE"
```

The example profile passes JSON validation with `motion_limits_configured`
set to `false`. Use the exact task instruction from the training data. Verify
camera identity and orientation at `640 × 480` and 30 FPS. The `timing` values
limit sample age and skew in seconds. Measure them at the workstation and use
those measurements to qualify the profile.

## 2. Probe and qualify the devices

Stop other clients for this arm, CAN motor, and camera pair before a device
probe. The probe requires fresh feedback from the disabled arm and gripper.
It checks the firmware joint limits and both cameras. The SDK uses status
requests over USB CDC and CAN to obtain a current reading.

```bash
python -m real_robot.control probe --config "$PROFILE"
```

Before the first jog or policy motion, have an operator qualify the available
workspace, mechanical support, physical emergency stop, and a local `motion`
profile with all of the following fields.

| Field | Configure or measure |
| --- | --- |
| `joint_min_rad`, `joint_max_rad` | Seven joint bounds in radians in `joint1` to `joint7` order. Fit the application workspace inside firmware limits with the driver's margin. |
| `joint_speed_rad_s`, `joint_accel_rad_s2` | Seven positive speed and acceleration limits for the driver. |
| `joint_torque_nm`, `max_arm_temp_c` | Seven measured torque stop thresholds in N·m and one temperature stop threshold in °C. The firmware supplies actuator-side torque limits. |
| `max_target_delta_rad` | Maximum target step from measured state and the previous accepted target, in radians. |
| `gripper_open_mm`, `gripper_speed_mm_s`, `gripper_force_n`, `max_gripper_temp_c` | Calibrated open stroke, jaw travel speed, grasp force, and temperature stop threshold. |
| `gripper_mode` | `calibrated_opening_rad_to_open_grasp`. The adapter uses the midpoint of calibrated travel to convert a requested opening angle into an open or grasp request. |
| `command_timeout_s` | Bound on time between accepted targets and age of a prediction's input. Use at least one 30 Hz control tick and measure the end-to-end budget including inference and device feedback. |

After authorizing movement, use one qualified joint and small approved values
for `JOINT`, `DELTA_RAD`, and `SECONDS_LIMIT`. The jog sends arm targets only.

```bash
python -m real_robot.control jog --config "$PROFILE" \
  --joint "$JOINT" --delta-rad "$DELTA_RAD" --seconds "$SECONDS_LIMIT" --confirm-motion
```

Compare the last measured position with the target and verify stopping while
the physical emergency stop is accessible. The normal stop asks the adapter
to hand the arm to firmware position hold. Emergency stop, power loss, or
transport failure can remove holding torque. Support the mechanism during early
tests and verify the physical emergency stop separately. Python and the host
OS can add jitter. Use measured feedback age and intervals to qualify motion.

## 3. Record a bounded demonstration

Use an existing approved demonstration service that publishes the
`litearm-lerobot` `record_info` and `record_status` streams on the same host.
The demonstration service owns the actuators. The recorder subscribes to its
status and opens the two cameras. Verify that the peer publishes the SHA-256 of
the local gripper calibration and is already in a stable following state.

```bash
RUN=data/real_robot/bus_table_episode_001
python -m real_robot.collection.record record --config "$PROFILE" \
  --port 17449 --arm-id armA --seconds "$EPISODE_SECONDS" --out "$RUN"
python -m real_robot.collection.record verify --run "$RUN"
```

Each recording command writes one accepted episode to a fresh run directory.
Review the printed video PTS error, frame count, and host skew. The LeRobot rows
store the measured joint and gripper state and the accepted demonstration target
before the servo rate limit. All eight fields use radians. `frames.jsonl` keeps
the source sequence and host timestamps. Camera timestamps mark host arrival
after RGB conversion. Arm and gripper sample times are reconstructed from the
source ages. The dataset's `timestamp` follows LeRobot's nominal 30 FPS grid.

`collection.json` and `lerobot_v3/meta/real_robot_collection.json` identify the
recorded task, action source, and calibration digest. Review
`recording_failure.json` for interrupted or rejected recordings.

## 4. Qualify and run a local checkpoint

Use the complete `pretrained_model/` directory and the local training data
referenced by `train_config.json`. Keep the underlying raw dataset available so
the preflight can recover its acquisition contract. For a masked dataset, use
the same `--mask-config` and `--mask-strategy` used for export. Projection also
needs the matching FK model and physical camera calibration. Compare the raw
and masked images using the existing [masking workflow](masking.md).

```bash
python -m real_robot.inference.run check \
  --config "$PROFILE" --checkpoint "$CHECKPOINT"
python -m real_robot.inference.run dry-run \
  --config "$PROFILE" --checkpoint "$CHECKPOINT" --device cpu \
  --observations "$RUN/lerobot_v3" --frame 0 --out data/real_robot/bus_table_dry_run_001
```

The dry-run writes the predicted chunk and reports `accepted_targets` as `0`.
A Bus Table simulation checkpoint uses metre-based gripper labels. Preflight for
this physical workflow requires the calibrated radian contract and two native
camera inputs. The live command verifies the real training source and matching
gripper calibration before it can enable the devices.

After authorizing robot motion, set `STEP_LIMIT` and `SECONDS_LIMIT` for the
bounded trial. Start with one action per local policy query and inspect the
timing before increasing the execution window.

```bash
python -m real_robot.inference.run execute \
  --config "$PROFILE" --checkpoint "$CHECKPOINT" --device cuda \
  --steps "$STEP_LIMIT" --seconds "$SECONDS_LIMIT" --confirm-motion \
  --out data/real_robot/bus_table_live_001
```

Inspect `result.json` and `timeline/` for inference, accepted targets, observed
feedback, and stop reason. The host watchdog operates while the policy is
computing and stops accepting targets after a timeout or feedback fault. Score
the physical grasp and placement separately from the software run. The supplied
automated checks use local data or substitute devices. Qualify device timing,
force limits, and stop behavior on the actual hardware before a full rollout.
