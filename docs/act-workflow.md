English | [简体中文](act-workflow.zh-CN.md)

# Train a LeRobot policy and evaluate ACT in MuJoCo

Use this guide to train a policy from a local LiteArm dataset, preserve the
training record, and run a saved ACT checkpoint against live MuJoCo
observations.

## 1. Prepare the environment

Run the commands from the repository root. The reference environment uses
Ubuntu 22.04, Python 3.10, LeRobot 0.4.4, MuJoCo 3.15.0, and CUDA PyTorch.
Activate the project environment and follow the setup guide for the Python
dependencies. MuJoCo rendering uses EGL by default. Preview encoding needs
FFmpeg with `libx264`. The ACT recipe initializes ResNet-18 from the local
TorchVision ImageNet cache. [Setup guide](setup.md)

~~~bash
cd /home/yd/wl/VLA/litearm-flash-aloha
conda activate litearm-lerobot
python -c 'from importlib.metadata import version; import torch; print(version("lerobot"), version("mujoco"), torch.cuda.is_available())'
ffmpeg -hide_banner -encoders | rg libx264
~~~

## 2. Prepare the split and train

The training entry point accepts a local LeRobot v3 dataset with RGB video
features and a named, contiguous episode range in `meta/info.json`. For the
outward-camera MuJoCo dataset, `train: 0:32` selects episodes 0 through 31.
These are 4,837 frames, and episodes 32 through 39 form the spatial holdout.
For a subset, the entry point uses LeRobot to write a derived dataset and
recompute its statistics from those episodes. LeRobot reads the state and
action normalization statistics from that derived dataset.

~~~bash
CASE="$PWD/data/act/mujoco_outward_20261125/mujoco"
RUN=$(mktemp -d "$PWD/data/act_workflow.XXXXXXXX")
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python scripts/train_lerobot_policy.py train \
  --dataset-root "$CASE/lerobot_v3" --split train \
  --config configs/act_mujoco_train.json --mixed-precision bf16 \
  --out "$RUN/training"
~~~

The recipe runs 2,400 updates with batch size 8. ACT predicts 32 actions
per observation. Its checkpoint configuration defaults to executing six
before the next query. The rollout profile in the next section uses 16.
Add `--steps 2` and choose a fresh output directory to verify the training
pipeline with a short run.

| Path under the training output directory | Contents |
| --- | --- |
| `training_data.json` | Source path, selected episodes, frame count, FPS, and camera keys |
| `train_config.json` and `train_command.sh` | Resolved LeRobot configuration and actual launch command |
| `train.log` and `train_metrics.csv` | Raw process output and loss, gradient norm, learning rate, and timing records |
| `train/checkpoints/<step>/pretrained_model/` | Model, policy configuration, and fitted input and output processors |
| `artifacts.json` | Run-relative paths to the logs, configuration, and final numbered checkpoint |

## 3. Load the checkpoint and run a held-out episode

Keep the full `pretrained_model` directory together, including both
`policy_*processor.json` files and their `.safetensors` state. The adjacent
`training_state` directory contains the optimizer and random-generator
state used to resume training.

The simulator uses the collection manifest for the object start, camera
preset, operator view, and cadence. State and action each have eight
components in order `joint1.pos` through `joint7.pos`, then `gripper.pos`.
The simulator receives absolute joint targets in radians and converts the
gripper opening from radians to its opening fraction using the saved span.
The two RGB inputs are `observation.images.front` and
`observation.images.wrist`. [Simulation assets and collection](simulation.md)

~~~bash
BASELINE="$PWD/data/runs/act_train_rollout_20261125"
python scripts/eval_act_mujoco.py \
  --checkpoint "$BASELINE/train/checkpoints/002400/pretrained_model" \
  --collection "$CASE/collection.json" --episode 36 \
  --sim-root "$PWD/../litearm-vla-sim" \
  --arm-root /home/yd/wl/sim/mujoco_sim_system \
  --config configs/act_mujoco_rollout.json --device cuda \
  --out "$RUN/rollout_ep0036"
~~~

Set `--checkpoint "$RUN/training/train/checkpoints/last/pretrained_model"`
to evaluate the freshly trained model. Use `--gripper-root` and
`--reference-contract` if those paths have moved since capture. Choose a
new output path for each trial. Use `--execute-steps 6` to test the shorter
execution window while retaining the other rollout settings.

The evaluator reads fresh camera frames and joint feedback for each
query, executes the chosen actions, and advances MuJoCo by 40 physics
substeps per action. The rollout profile checks lift, plate contact, and
cube drift across 15 frames. After a stable placement, the runner ends
early when the gripper opens and the tool rises to 0.38 m. The output
contains `result.json`, the state and action trace `act_rollout.npz`, and
the synchronized preview `act_rollout.mp4`. The trace stores both the
policy's unnormalized targets and the commands applied after limit
clipping. Read `result.json` for the physical `success` flag and the stop
reason. Simulation time and wall time are recorded separately.

## 4. Inspect the baseline and reuse the tools

Open `$BASELINE/artifacts.json` for the original commands, dataset
statistics, numbered checkpoint, and both episode files. The archived
log contains 48 training measurements. Logged loss was 0.691 at step 50
and 0.088 at step 2,400.

| Episode 36, same checkpoint | Observed outcome |
| --- | --- |
| Execute six steps per query | The gripper missed the cube |
| Execute 16 steps per query | The cube rose 72.9 mm and settled 12.2 mm from plate center. Placement and retreat took 4.37 s of simulated time |

The evaluation compares execution windows on one fixed spatial holdout.
Use separate results for new starting locations and policies.

Validation of the reusable entry points covered a two-step CUDA training
run with checkpoint export and a CUDA closed-loop rerun of episode 36.
The rerun placed the cube and retreated in 130 steps, or 4.33 s of
simulated time. The CPU check loaded the same checkpoint and executed two
control steps.

- To use another LeRobot policy, supply its training JSON to the same `train` command. Verify that its camera keys, action dimensions, and units match the source dataset and the execution adapter.
- To adapt the simulator, keep the model and saved preprocessor and postprocessor interface, then supply observations and execute commands in the new scene. The ACT adapter in this guide uses the original RGB with the simulated operator. For a masked dataset, apply the same calibrated transform before policy preprocessing. [Masking guide](masking.md)
- To export metrics from another LeRobot 0.4.4 log, use the `metrics` subcommand. The CSV keeps a rounded label such as `2K` in `step_label` and fills `step` when the exact value is present.

~~~bash
python scripts/train_lerobot_policy.py metrics \
  --log "$BASELINE/train.log" --out "$RUN/baseline_metrics.csv"
~~~
