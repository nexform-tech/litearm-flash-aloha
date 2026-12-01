English | [简体中文](validation.zh-CN.md)

Use this guide to check a change to LiteArm Flash ALOHA and find the recorded
results for masking, LeRobot v3, and simulation. Run the CPU suite from the
repository root with the `test` and `lerobot` extras installed.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider
```

## Module split checks

The lightweight check for issue #17 used Python 3.10.22, LeRobot 0.4.4, and
MuJoCo 3.15.0. It covered the module boundaries and one small run through the
MuJoCo data, training, and inference entry points.
[Recorded results](evidence/module_split_smoke.json)

| Check | Recorded result |
| --- | --- |
| CPU regression and CLI entry points | 43 tests passed, including native LeRobot export and masking checks. Twelve existing host commands returned `--help`. |
| New headless MuJoCo capture and read-back | 2 accepted episodes in distinct train and test cells, 297 frames per camera at 640 × 480 and 30 Hz. The verifier matched state and action against the traces and reported zero video PTS error. |
| ACT training | One CPU optimizer step on the pilot's 148 training frames. The resulting checkpoint and its two processors loaded successfully. |
| ACT closed-loop smoke | The archived checkpoint made two queries and executed two actions in held-out episode 36. The two-step budget stopped the rollout before task completion. |
| SmolVLA inference | One CPU query on an archived MuJoCo observation produced a finite `50 × 8` action chunk. |
| Isaac Sim | Sampled both cameras and aligned state and action from an archived train episode and an archived test episode. The revised SDK entry points received static checks. A new Isaac capture and closed-loop rollout remain unverified for this change. |

## Verify the simulation and physical workflow split

The MuJoCo migration check used one training and one holdout episode with the
same seed, assets, and starting positions before and after the move. The
recorded states and targets matched, and both cameras decoded 297 frames with
zero video PTS error. The four-step Bus Table SmolVLA run reached its step
budget and saved the dual-camera rollout and trace. CPU actions varied across
repeated runs of the original implementation as well.

The Isaac SDK recorded and exported one 148-frame episode and ran a separate
two-step ACT rollout through the host policy launcher. The physical-workflow
smoke test used a substitute demonstration source and cameras. The one-episode
LeRobot export decoded six frames per camera with zero PTS error. Local ACT
dry-run returned a `2 × 8` action chunk and accepted zero device targets.
The real-robot preflight rejected a metre-based Bus Table simulation checkpoint.
For site acceptance, use the staged commands. [Real-robot guide](real-robot.md)

## Repeat the MuJoCo and ACT smoke checks

Run these sections in the same Bash session from the repository root. Activate
the host environment with the `lerobot` and `sim` extras and check that `jq`
and FFmpeg with `libx264` are available. The example uses the workstation's
outward-camera collection and archived ACT checkpoint. Point `ARM_ROOT` and
`GRIPPER_ROOT` at your local asset checkouts. [Simulation inputs](simulation.md)

### 1. Collect one episode per split

```bash
CASE="$PWD/data/act/mujoco_outward_20261125/mujoco"
ARM_ROOT="${ARM_ROOT:-$PWD/../../sim/mujoco_sim_system}"
GRIPPER_ROOT="${GRIPPER_ROOT:-$PWD/../../litearm-PhyAgentOS/upstream/litegrip-mujoco}"
RUN=$(mktemp -d /tmp/litearm-module-check.XXXXXXXX)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python scripts/collect_flash_aloha_sim.py collect \
  --train 1 --test 1 --seed 1123 --camera table_outward --operator none \
  --start-manifest "$CASE/collection.json" --arm-root "$ARM_ROOT" \
  --gripper-root "$GRIPPER_ROOT" --out "$RUN/mujoco"
python scripts/verify_flash_aloha_data.py verify --run "$RUN/mujoco"
```

Read `dataset_validation.json` under `$RUN/mujoco`. The two split counts should
be one each, and both decoded camera frame counts should equal `frames`. The
verifier also checks row and trace alignment and requires video PTS error at or
below 1 ms. Inspect `attempts.jsonl` if no attempt in the selected cell passes.

### 2. Save a checkpoint after one CPU training step

```bash
jq '.policy.device = "cpu" | .policy.pretrained_backbone_weights = null
    | .dataset.video_backend = "pyav" | .batch_size = 1
    | .num_workers = 0 | .save_freq = 1' \
  configs/act_mujoco_train.json > "$RUN/act_train_config.json"

CUDA_VISIBLE_DEVICES='' python scripts/train_lerobot_policy.py train \
  --dataset-root "$RUN/mujoco/lerobot_v3" --split train --steps 1 \
  --config "$RUN/act_train_config.json" --out "$RUN/act_train"
jq -r '.checkpoint' "$RUN/act_train/artifacts.json"
```

This run initializes the backbone locally and exercises the training and save
path. The printed checkpoint path is relative to `$RUN/act_train`. Inspect
`train.log` and `train_metrics.csv` for the optimizer step. Use the ACT guide
for the full training recipe. [ACT workflow](act-workflow.md)

### 3. Execute two control steps with the archived ACT checkpoint

```bash
BASELINE="$PWD/data/runs/act_train_rollout_20261125"
jq '.max_steps = 2 | .stable_frames = 2 | .execute_steps = 1' \
  configs/act_mujoco_rollout.json > "$RUN/act_rollout_config.json"

CUDA_VISIBLE_DEVICES='' python scripts/eval_act_mujoco.py \
  --collection "$CASE/collection.json" --episode 36 \
  --checkpoint "$BASELINE/train/checkpoints/002400/pretrained_model" \
  --arm-root "$ARM_ROOT" --gripper-root "$GRIPPER_ROOT" --device cpu \
  --config "$RUN/act_rollout_config.json" --out "$RUN/act_rollout"
jq '{steps, queries, stop_reason, success}' "$RUN/act_rollout/result.json"
```

Expect two steps, two queries, and `stop_reason` equal to `maximum_steps`.
The recorded `success` is `false` because this check stops at two steps. Use
the full rollout settings to test pick-and-place completion. For a new Isaac
capture or the SmolVLA evaluation recipes, use the dedicated guides.
[Simulation](simulation.md) [SmolVLA evaluation](mask-ablation.md)

## Verify Bus Table recording and playback

Run the Bus Table deployment example with `--max-steps 120`. In the
reference smoke, training episode 0 with seed 219 ran for the full 120-step
budget. Open the printed loopback URL during the rollout. After the replay
prompt, confirm that `timeline/status.json` reports a complete recording
and that `ffprobe` decodes the same number of frames as the executed steps
in `result.json`. Press Ctrl+C to close the HTTP service.
[Deployment command and file checks](deployment-trace-viewer.md#3-record-a-bus-table-episode-and-watch-it-live)

This check covers startup, recording, and replay. Use a complete episode
and its placement result when evaluating a checkpoint's task success.

## Earlier repository extraction checks

- The CPU suite passed 40 tests on Ubuntu 22.04, Python 3.10, and LeRobot 0.4.4.
  The native round trip verifies that the source hashes and exported values
  for timestamps, frame indices, tasks, state, and actions remain equal
  across two episodes. It also checks the gripper field and pre-encoding
  RGB audit.
- The headless MuJoCo pilot passed two episodes, one per spatial split. Each
  camera has 612 decoded frames with zero reported PTS error. The verifier
  compared the state/action rows against the saved traces. [MuJoCo pilot validation](evidence/mujoco_pilot_validation.json)
- The Isaac Sim PhysX pilot recovered two accepted episodes from 10 logged
  attempts. The second episode required a new set of grasp height offsets.
  Both cameras decoded 426 frames with zero reported PTS error. [Isaac pilot validation](evidence/isaac_pilot_validation.json)
- The Isaac Sim paired-render pilot used `cal_rear`, one recorded state and
  four views, with one operator-present and one clean frame per view. The projection parity
  check passed with a resolution IoU of 0.99733. [Paired pilot parity](evidence/paired_pilot_parity.json)

## Archived reproduction

| Evidence | Recorded result |
| --- | --- |
| [Projection parity](evidence/archived_mask_parity.json) | Three archived simulation states. Operator and clean input share identical masks and the minimum resolution IoU is 0.99435 |
| [Isaac v3 read-back](evidence/isaac_archive_validation.json) | 24 PhysX episodes, 18 training and 6 held out by position, 5,112 frames per camera |
| [MuJoCo v3 read-back](evidence/mujoco_archive_validation.json) | 240 MuJoCo episodes, 192 training and 48 held out by position, 73,440 frames per camera |
| [Synthetic diagnostic](evidence/synthetic_policy.png) | Planar policy comparison among raw, hand-band mask, full mask, and background-reference conditions |

On this workstation, the current simulation datasets and shared evidence are
under `data/datasets/bulk_smoothed_20261125/`.
Open the native roots `isaac_v3/lerobot_v3/` and `mujoco/lerobot_v3/`.
Run `sha256sum --check evidence/lerobot_datasets.sha256` from the dataset
directory to verify both datasets. The earlier 2026-11-23 batch was pruned;
its evidence and small metadata remain under
`data/archive/bulk_original_20261123/`.

The original Chinese reports link to evidence in the local archive and the
original workspace. [Method guide](evidence/zh-CN/FLASH_ALOHA_GUIDE.md) ·
[Masking reproduction](evidence/zh-CN/FLASH_ALOHA_REPRO_REPORT.md) ·
[Simulation collection](evidence/zh-CN/FLASH_ALOHA_SIM_COLLECTION.md)

Full Isaac revalidation reads the original trajectories in `occlusion-masking`.
The earlier preprocessing evidence is under that workspace's
`isaac/outputs/flash_aloha_repro_20261119/`. These metrics describe the recorded
simulator or synthetic scene. A physical rig requires its own calibration and
visibility validation.

## Repeat the synthetic diagnostic

Install the `bench` extra and start a short CPU smoke run from the checkout
root. The four conditions write separate checkpoints and a metrics JSON.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python scripts/run_flash_aloha_policy.py \
  --train 64 --val 4 --test 4 --epochs 1 --out data/flash_diagnostic_smoke
```
