English | [简体中文](architecture.zh-CN.md)

This reference helps developers integrate one stage of LiteArm Flash ALOHA or
trace a complete simulation or physical run. It shows which modules exchange observations,
datasets, masks, checkpoints, and action chunks.

## Workflow modules

The Python packages live directly under `src/`. Run the script entry points
from the repository root. Use the host extras or the Isaac Sim SDK runtime for
the stage you need. [Environment setup](setup.md)

| Module | Input and output | Implementation and entry points |
| --- | --- | --- |
| `simulation` | Takes a robot model, scene settings, a reset pose, or an action. Returns simulated state and renders cameras when requested. | `simulation.mujoco` builds and resets the scene and provides `Replay` for rendering recorded poses. Isaac collection and evaluation share `simulation/isaac/pick_place_scene.py`. [Simulation guide](simulation.md) |
| `simulation.control` | Takes the object start, pick-and-place waypoints, and gripper feedback. Produces time-sampled absolute joint targets and opening targets. | `simulation.control.pick_place` plans and executes the MuJoCo script. `simulation.control.trajectory` samples the trajectory. `simulation.control.isaac` holds the grasp and release gate conditions. |
| `simulation.collection` | Takes a simulated trajectory, synchronized images, and a spatial split. Writes a native Dataset v3.0 and run metadata. | Use `scripts/collect_flash_aloha_sim.py` or `isaac/collect_flash_aloha.py`. Use `scripts/prepare_lerobot.py` to inspect, preview, or mask an existing dataset and `scripts/verify_flash_aloha_data.py` to export Isaac recordings or verify a collection. |
| `masking` | Takes named camera images and the state measured at the same step. Returns RGB with the configured pixels set to black. | `masking.FlashTransform` binds image keys and state names. `masking.FlashAlohaMasker` applies fixed regions or projects FK geometry into the camera. [Masking guide](masking.md) |
| `training` | Takes a local LeRobot dataset and a recipe. Writes the resolved configuration, training logs, metrics, and a checkpoint with its processors. | Use `scripts/train_lerobot_policy.py` for the ACT recipe and `scripts/train_smolvla_action_expert.py` for local SmolVLA action-expert training. [ACT workflow](act-workflow.md) [SmolVLA recipe](mask-ablation.md) |
| `simulation.inference` | Takes a checkpoint and live or recorded observations. Returns an action chunk and records results when running a simulation rollout. | Use `scripts/deploy_bus_table.py` for Bus Table with a live viewer and `scripts/eval_policy_bus_table.py` for batch evaluation. Use `scripts/eval_act_mujoco.py` for the ACT baseline, `scripts/eval_policy_mujoco.py` for the small-cube LeRobot workflow, or `scripts/eval_policy_isaac.py` to launch Isaac and the local TCP server. |

The host and Isaac script entry points import the workflow packages. The three
`real_robot` subpackages handle read-only demonstration recording, device
feedback and bounded control, and local policy dry-run and execution. The
`shared` package supplies LeRobot I/O, checkpoint loading, and trace formats.
The physical workflow uses calibrated gripper opening angles and checks the
device and policy profiles. [Real-robot guide](real-robot.md)

```mermaid
flowchart LR
    Control[Scripted control] --> Simulation[Simulation]
    Simulation --> Collection[Episode collection]
    Collection --> Raw[Raw LeRobot v3]
    Raw --> Training[Policy training]
    Raw --> Export[Optional masked export]
    Export --> Training
    Training --> Checkpoint[Checkpoint and processors]
    Checkpoint --> Inference[Policy inference]
    Simulation --> Live[Live RGB and state]
    Live --> Inference
    Inference -->|Action chunk| Simulation
```

Each simulator supplies scene and camera code to both collection and evaluation.
Data export and inference use the same `FlashTransform` implementation. In a
closed loop, the evaluator reads new frames and state before requesting the next
action chunk.

## Dataset fields and timing

Read feature names and dimensions from `lerobot_v3/meta/info.json`. Read the
camera preset, units, gripper span, and accepted start positions from the run's
`collection.json`. The entries below describe the recorded LiteArm simulator
configuration used in the module split check.

| Field | Layout and units | Meaning |
| --- | --- | --- |
| `observation.images.front`, `observation.images.wrist` | RGB video per camera. The checked run records `640 × 480` pixels. The masker takes `H × W × 3` `uint8` arrays. | Front and wrist frames rendered for the measured state in the same row. LeRobot decodes `3 × H × W` tensors. `shared.lerobot.to_rgb` converts them for masking. |
| `observation.state` | `float32[8]` ordered as `joint1.pos` through `joint7.pos`, then `gripper.pos`. All eight values are in radians. | Measured joint positions and gripper opening before the action for that row. |
| `action` | `float32[8]` with the same names. The first seven values are absolute joint targets in radians. The eighth is target opening in radians. | Command applied after reading the observation. |
| `timestamp`, `frame_index` | Seconds and a zero-based index within the episode. At 30 Hz, `timestamp = frame_index / 30`. | Align the state, command, and camera frames within an episode. |
| `index`, `episode_index`, `task` | Global row index, episode number, and task text. | Locate the row in the dataset and provide the instruction to a language-conditioned policy. |

Convert `gripper.pos` to a simulated opening fraction by dividing by
`gripper.sim_full_open_rad`. The recorded MuJoCo span is `1.14 rad`, so
`0.57 rad` represents half open. Closed is `0 rad`. The Isaac plan stores the
span as `gripper_span_rad`. Isaac converts the opening fraction to position
targets for the two finger slides.

At the recorded 30 Hz, each row is `1/30 s` apart. MuJoCo advances 40 physics
steps per action at 1,200 Hz. Isaac Sim advances four steps at 120 Hz. Use the
manifest FPS when interpreting another run. The collection assigns training
and holdout episodes by workspace grid cell. The verifier checks that the
splits share zero cells and that rows, traces, and video timestamps agree.
[Simulation guide](simulation.md)

### Bus Table data contract

Bus Table uses the same channel order and the two camera names above.
`collection.json` records `state_units` as seven joint radians followed by
metres of gripper slide travel. `action_units` records the corresponding
absolute position targets. Deployment checks the task and units against the
training collection and the shapes and camera dimensions against the
checkpoint. It feeds the rendered RGB observations to the saved processors.

For a deployment scene, read the original layout and seed from
`meta/bus_table_episodes.jsonl` or from the archived `initial_positions.csv`.
To establish that a scene was used in training, check the checkpoint's
`train_config.json` for both the dataset root and the selected episode IDs.
Use this together with the recorded layout when comparing dataset versions.
[Dataset management](bus-table-dataset-management.md)

The Bus Table playback video uses the configured FPS, with one frame per
completed control step. `control_period_s` records the physics step budget
for each action. For example, at 30 FPS with a 1 ms physics timestep, the
runner executes 33 physics steps per action. Measure actual command gaps
from `command_consumed` timestamps on the host monotonic clock.

## Masking contract

`FlashTransform` takes a YAML path, strategy name, camera sizes as `(width,
height)`, ordered state names, and a joint unit for projection. `region` uses
normalized image coordinates. `project` uses link forward kinematics and
camera intrinsics and extrinsics to map 3D points in metres into pixels. The
projection selects `joint1.pos` through `joint7.pos` by name and converts
degrees to radians when configured. The dataset retains `gripper.pos`.

When a checkpoint was trained on masked images, apply the same transform to
live RGB and synchronized state before policy resizing and normalization.
Compare the export audit's `flash_contract` with
`transform.contract()`. The contract records the strategy and calibration
digests under `masker`, plus camera sizes, joint unit, state names, and FK joint
order. When the contract differs, resolve the configuration, camera geometry,
or state mapping before reusing the checkpoint. Compare offline and online
pixels before video encoding. [Masking guide](masking.md)

## Policy execution

Training writes `train/checkpoints/<step>/pretrained_model/`. Keep the model,
`config.json`, and both processor configurations with their saved state. The
ACT entry point builds a derived dataset and recomputes normalization statistics
when you select a subset of episodes.
The ACT rollout uses `execute_steps` from `configs/act_mujoco_rollout.json` or
the `--execute-steps` override. General evaluation can set `--n-action-steps`.
Read the checkpoint configuration for the prediction length and keep the
execution window within that chunk. The reference ACT checkpoint predicts 32
actions, and the rollout profile executes 16. At 30 Hz that window advances
about 0.53 s in simulation before another query, barring an early stop. See
`simulated_seconds` and `wall_seconds` in `result.json` for the two time bases.
[ACT workflow](act-workflow.md)

Bus Table keeps the control loop and the trace recorder in the host process.
Async mode uses one worker to prepare the next action chunk. The viewer
serves the recorded timeline from a separate loopback HTTP thread. The
deployment entry keeps this service available after the rollout so you
can inspect the completed recording. [Deployment and replay](deployment-trace-viewer.md)

MuJoCo evaluates in the host Python process. For Isaac Sim, the host launcher
starts the policy server on loopback and runs physics and camera capture in the
Isaac SDK process. The client sends `front` and `wrist` RGB, eight state values,
and task text. The server applies the selected mask and policy processors and
returns a `float32[N, 8]` action chunk. For port or startup failures, inspect
`policy_server.log` and `isaac_eval.log`. [Isaac and MuJoCo evaluation commands](mask-ablation.md)

## Run artifacts

Keep settings and calibration under `configs/`. Write each run to a fresh
directory under `data/` or outside the checkout. Preserve the source data so
you can compare a derived or recollected run against it.

| Artifact | Use |
| --- | --- |
| `collection.json`, `attempts.jsonl` | Find the scene configuration, accepted episodes, and failed attempts with their recorded reasons or measurements. |
| `traces/episode_*.npz`, `lerobot_v3/` | Compare simulated trajectories against native dataset rows and encoded video. Isaac raw captures store `trajectory.npz` in each capture directory. |
| `dataset_validation.json` | Review frame counts, spatial holdout, video PTS error, and read-back checks. |
| `meta/occlusion_workflow.json` | Identify the source and mask configuration of a derived dataset and inspect the pre-encoding RGB audit. |
| `training_data.json`, `train_config.json`, `train.log`, `artifacts.json` | Trace the training subset, resolved recipe, and checkpoint. |
| `result.json`, rollout `.npz` and `.mp4` | Separate executed actions, stop reason, and physical success in simulation from the visual preview. |
| Bus Table `summary.json`, episode `timeline/`, and `encoder.log` | Locate the selected episode, inspect the inference and control event sequence, and diagnose encoding errors. |

For the two-episode module split pilot, read the recorded outcomes and repeat
the light smoke tests. [Validation](validation.md)
