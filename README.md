English | [简体中文](README.zh-CN.md)

LiteArm Flash ALOHA helps robotics developers prepare single-arm demonstrations
for learning and apply the same RGB mask at inference. It previews and exports
local LeRobot v3 datasets, collects scripted LiteArm and LiteGrip pick-and-place
episodes in simulation, and supports local ACT and SmolVLA training and evaluation.

## Quick start

From the checkout root, create an isolated Python 3.10 environment and run a
fixed-region mask on a synthetic RGB image.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python - <<'PY'
import numpy as np
from occlusion_masking import FlashAlohaMasker

camera = 'observation.images.front'
masker = FlashAlohaMasker('overhead_left_edge', 'configs/flash_region_example.yaml')
rgb = np.full((48, 64, 3), 255, dtype=np.uint8)
masked, _ = masker.mask({camera: rgb}, np.empty(0))
print(int(np.count_nonzero(masked[camera][:, :, 0] == 0)))
PY
```

The example prints `384` black pixels from a `48 × 64` synthetic frame. It
exercises the in-memory mask and uses the base Python dependencies.

## Choose a runtime

The reference host uses Ubuntu 22.04 and Python 3.10. Use the active project
environment for host scripts.

| Workflow | Requirements |
| --- | --- |
| Mask an in-memory RGB frame | `python -m pip install -e .`. Calibrated FK projection also needs the `sim` extra, matching MJCF, and camera calibration. |
| Preview or export LeRobot v3 data | `python -m pip install -e '.[lerobot]'`, which pins LeRobot to `0.4.4`. |
| Collect or evaluate in MuJoCo | `python -m pip install -e '.[sim,lerobot]'`, MuJoCo `3.15.0`, the LiteArm and LiteGrip assets, and EGL for headless rendering. |
| Collect or evaluate in Isaac Sim | Isaac Sim 6.1 with its bundled Python and an RTX device. Use host Python for target planning, LeRobot export, and the policy server. |

The setup guide lists the FFmpeg requirements and how to verify your Python
environment. [Environment setup](docs/setup.md)

## Run a workflow

### Deploy Bus Table and open the viewer

From the repository root, activate the MuJoCo environment. Set
`CHECKPOINT` to the full `pretrained_model/` directory and `CATALOG` to the
matching dataset's `meta/bus_table_episodes.jsonl`. Choose an episode ID in
that catalog.

```bash
python scripts/deploy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --lookahead-steps 2 --blend-steps 4
```

Open the `Trace viewer` address printed in the terminal. The deployment creates
a fresh directory under `data/`, saves the front and wrist views in
`rollout.mp4`, and records a replayable `timeline/`. After the rollout, use
Ctrl+C to close the viewer. Use `--no-view` for a run that exits after recording.
For training-scene input paths, synchronous comparison, and artifact checks,
follow the deployment guide. [Bus Table deployment and replay](docs/deployment-trace-viewer.md#3-record-a-bus-table-episode-and-watch-it-live)

### Inspect and preview an existing dataset

From the repository root, activate the Python environment with the `lerobot`
extra. The example uses a local outward-camera archive if available. Set
`SOURCE` to your own LeRobot v3 root or follow the simulation guide to create
one. The dataset root contains `meta/info.json`, `data/`, and `videos/`.
[Simulation guide](docs/simulation.md)

```bash
SOURCE="${SOURCE:-$PWD/data/act/mujoco_outward_20261125/mujoco/lerobot_v3}"
RUN=$(mktemp -d /tmp/litearm-mask-preview.XXXXXXXX)

python scripts/prepare_lerobot.py inspect --root "$SOURCE"
python scripts/prepare_lerobot.py flash --root "$SOURCE" --video-backend pyav \
  --config configs/flash_region_example.yaml --strategy overhead_left_edge \
  --preview-episode 0 --output "$RUN/preview"
```

Open `$RUN/preview/observation.images.front/00000000.png` for a side-by-side
comparison and `preview.json` for per-frame change fractions. For a training
export, use a fresh output directory and check the new dataset's
`meta/occlusion_workflow.json`. [Masking guide](docs/masking.md)

### Collect a simulated demonstration

Use `scripts/collect_flash_aloha_sim.py collect` for MuJoCo or its `plan` mode
to generate scripted targets for Isaac Sim. The Isaac launcher at
`isaac/collect_flash_aloha.py` records the PhysX trajectory and camera streams.
Use `scripts/verify_flash_aloha_data.py isaac-export` to convert an Isaac capture
to native LeRobot v3. Run `verify` to check the dataset against the traces and
video timestamps. [Simulation guide](docs/simulation.md)

For Bus Table, use `plan_bus_table_layouts.py` to prepare candidate layouts,
`collect_bus_table_sim.py` to record accepted episodes, and
`finalize_bus_table_collection.py` to export the dataset. Use the generated
`meta/bus_table_episodes.jsonl` to select an exact scene for deployment.
[Bus Table collection](docs/simulation.md#6-collect-a-lerobot-v3-bus-table-dataset) · [Dataset release and checks](docs/bus-table-dataset-management.md)

### Train and run a checkpoint

Use `scripts/train_lerobot_policy.py` with `configs/act_mujoco_train.json` for
ACT. For SmolVLA action-expert training, use
`scripts/train_smolvla_action_expert.py`. Retain the full `pretrained_model/`
directory so inference can load the model and its input and output processors.
[ACT workflow](docs/act-workflow.md) · [SmolVLA workflow](docs/mask-ablation.md)

Use `scripts/eval_act_mujoco.py` for the ACT baseline and
`scripts/eval_policy_mujoco.py` for general LeRobot evaluation.
`scripts/eval_policy_isaac.py` runs the policy in host Python through a local
TCP server and runs simulation in the Isaac SDK. If training used masked images,
match the mask configuration and input camera geometry at inference.
[Policy execution](docs/architecture.md#policy-execution)

## Repository layout

| Module | Location | Responsibility |
| --- | --- | --- |
| Simulation | `src/occlusion_masking/simulation/`, `isaac/pick_place_scene.py` | Scene reset, camera rendering, and calibration shared by collection and evaluation. |
| Control | `src/occlusion_masking/control/` | Scripted pick-and-place, trajectory sampling, and gripper gates. |
| Collection | `src/occlusion_masking/collection/`, `isaac/collect_flash_aloha.py` | Episode recording, LeRobot export, spatial split, and dataset verification. |
| Masking | `src/occlusion_masking/masking.py`, `src/occlusion_masking/flash_aloha.py` | Shared `FlashTransform`, fixed regions, and calibrated FK projection. |
| Training | `src/occlusion_masking/training/` | Policy recipes, metrics, and checkpoints. |
| Inference | `src/occlusion_masking/inference/`, `isaac/eval_policy.py` | Checkpoint loading, action prediction, and simulated rollouts. |

Host commands live in `scripts/`. Tracked recipes and calibration live in
`configs/`. Write generated datasets, logs, and checkpoints to fresh directories
under `data/` or outside the checkout. [Architecture](docs/architecture.md)

## Data and run artifacts

- **Observations and actions.** `observation.images.front` and `observation.images.wrist` hold the camera streams. `observation.state` and `action` each have eight values ordered as seven joints and `gripper.pos`. Arm targets are absolute joint positions in radians. The small-cube workflow expresses gripper opening in radians, with zero closed. Bus Table records the gripper slide in metres. Read the units, range, and FPS from the run's `collection.json`. [Data contract](docs/architecture.md#dataset-fields-and-timing)
- **Collection.** `collection.json` describes the scene and accepted episodes. `attempts.jsonl` records attempts. `dataset_validation.json` reports row alignment, split coverage, and video PTS error.
- **Training and inference.** `artifacts.json` locates the training configuration, logs, and checkpoint. Use the checkpoint's `train_config.json` to identify its training episodes. The rollout `result.json` records executed steps, stop reason, and simulated placement outcome. Bus Table adds `trace.npz`, replay events, encoder diagnostics, and a run-level `summary.json`.

## Validation

The module split passed 43 CPU tests. The new MuJoCo pilot recorded two accepted
episodes with 297 frames per camera and zero reported video PTS error. ACT
completed one CPU training step and a separate two-step rollout with an archived
checkpoint. One CPU SmolVLA query produced a `50 × 8` action chunk. For Isaac Sim,
the check covered sample read-back from the archive and static SDK entry-point
checks. [Recorded results](docs/evidence/module_split_smoke.json)

Use the validation guide to repeat the MuJoCo and ACT smoke checks.
[Validation guide](docs/validation.md)

Find the full set of guides, external sources, and license information.
[Documentation index](docs/index.md) · [Provenance](docs/provenance.md)
