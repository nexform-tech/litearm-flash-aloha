English | [简体中文](simulation.zh-CN.md)

This guide runs the scripted LiteArm red-cube task and the paired occlusion
rendering workflow. The collectors preserve traces, camera recordings, and the
spatial train/test split so that each dataset can be audited.

## 1. Prepare the simulation inputs

Run from the checkout root. Activate the host environment with the `sim` and
`lerobot` extras. Adjust the following paths to trusted local checkouts and an
installed Isaac Sim launcher. The paths remain read-only during the run.

```bash
SIM_ROOT="$PWD/../litearm-vla-sim"
ARM_ROOT="$PWD/../mujoco_sim_system"
GRIPPER_ROOT="$PWD/../litegrip-mujoco"
REFERENCE="$PWD/../lerobot_robot_litearm/src/lerobot_robot_litearm/_hardware/contract.py"
ISAAC="$HOME/isaacsim/python.sh"
USD="$SIM_ROOT/isaac_usd/litearm7_pick_place.usd"
MODEL="$SIM_ROOT/isaac_usd/mjcf/litearm7_gripper.xml"
mkdir -p data
RUN=$(mktemp -d "$PWD/data/flash_sim.XXXXXXXX")
```

The simulation code uses `SIM_ROOT/src/litearm_vla_sim`. The arm and gripper
checkouts provide the MJCF, meshes, and Python constants. The reference module
provides camera geometry and the feature names. Reading the two Python
constant modules executes their top-level code. [Input provenance](provenance.md)

Both collectors record state, action and camera frames at 30 Hz. MuJoCo steps
physics at 1,200 Hz and Isaac Sim at 120 Hz. The upstream single-arm task sets
its robot sample and action rate to 100 Hz and defines the camera mode
separately. [Upstream task configuration](../upstream/flash-aloha/src/config/tasks/single_arm.yaml)

The quintic trajectory starts with the tool at 0.480 m and returns to an
elevated pose at 0.465 m after release. The two targets differ by 35 mm and
about 8.5 degrees. The default `table_outward` camera is at world Z = 0.98 m
with a 39-degree vertical field of view. Its optical axis points about
10 degrees farther away from the arm base than `table_high`.

The trajectory carries velocity through compatible waypoints. During `descend`,
the gripper moves from fully open to 55% of its opening range, a nominal pad
gap of about 49 mm for the 24 mm cube. At 30 Hz, `settle` takes one frame before
the remaining closure. The nominal post-closure hold and the final settle each
take 0.10 seconds. The per-axis command limits are 2.05 rad/s and 8.0 rad/s²
for the arm and 3.40 rad/s and 17.0 rad/s² for the jaw opening. The Isaac Sim
collector sets the two jaw drives to 18 N·s/m damping for this profile to
suppress rebound between partial and final closure.

Use the trace's `state` and `tool_pose` to measure simulated motion. Each
`tool_pose` row contains the gripper base position in metres and its world
quaternion in WXYZ order. The `jaw_contact` trace has one Boolean per jaw in
right, left order. MuJoCo uses active pad-to-cube contacts and Isaac Sim
uses per-finger contact forces of at least 0.03 N. An accepted episode must
have no sampled jaw-to-cube contact through `settle` and contact on both
jaws on the first frame of `lift`. The five-finger skin uses the opening
written into `observation.state` for the same camera frame. The view hides
the overlapping orange end-effector reference mesh and the TCP marker.

## 2. Collect a MuJoCo pilot

Both collectors default to one episode per split for exploration. MuJoCo
headless rendering defaults to EGL.

```bash
python scripts/collect_flash_aloha_sim.py collect --train 1 --test 1 --seed 1123 \
  --sim-root "$SIM_ROOT" --arm-root "$ARM_ROOT" --gripper-root "$GRIPPER_ROOT" \
  --reference-contract "$REFERENCE" --out "$RUN/mujoco"
python scripts/verify_flash_aloha_data.py verify --run "$RUN/mujoco"
```

A passing run has contact with the plate, at least 25 mm of lift, and a stable
placement. It writes native videos and features under `lerobot_v3/`, original
state and action traces under `traces/`, and evidence in `attempts.jsonl`,
`collection.json`, and `dataset_validation.json`. Use the `probe` mode with a
fresh output path to compare simulated camera viewpoints and projected masks.
Its `--mask-model` defaults to `MODEL` in the selected `SIM_ROOT`.

To repeat a previous run, pass its `collection.json` as `--start-manifest`
to `collect` or `plan`. Set `--train` and `--test` to the desired counts.
The collector tries the archived cube position and yaw first. Further position
attempts stay in the same spatial cell and split. Use a fresh `--out` for the
new recording.

## 3. Record and export an Isaac Sim pilot

The host Python uses MuJoCo to generate targets. Isaac uses PhysX to decide
contact and placement and RTX to record the cameras. Run a single Isaac process
at a time. Check that `ffmpeg` supports `ffv1` for raw recording.

```bash
ffmpeg -hide_banner -encoders 2>/dev/null | rg ffv1
python scripts/collect_flash_aloha_sim.py plan --train 1 --test 1 --seed 1123 \
  --sim-root "$SIM_ROOT" --arm-root "$ARM_ROOT" --gripper-root "$GRIPPER_ROOT" \
  --reference-contract "$REFERENCE" --out "$RUN/plans"
"$ISAAC" --no-ros-env isaac/collect_flash_aloha.py --usd "$USD" \
  --plans "$RUN/plans" --out "$RUN/isaac_raw"
python scripts/verify_flash_aloha_data.py isaac-export \
  --raw "$RUN/isaac_raw" --out "$RUN/isaac_v3"
python scripts/verify_flash_aloha_data.py verify --run "$RUN/isaac_v3"
```

Use `--probe --limit 1` on a separate capture path for camera images, or
`--physics-only --limit 1` for contact and pose checks. To assemble accepted
recordings across separate runs, use `isaac-recover` with the original
`--plans` and one `--capture` per raw run, then export from the recovered
directory. Inspect `attempts.jsonl` for measured opening, jaw contact forces,
and failures. Isaac requires both jaws to contact the cube before lifting
and both to open and lose contact before retreating. Each check must hold for
three frames. The raised trajectory allows up to 0.20 seconds of extra waiting
after the nominal phase.
The grasp height candidates default to `8 10 6 12 4 14` mm above the original IK
target. The release target is 10 mm higher to let the jaws open above the plate.
Adjust these with `--isaac-grasp-height-offset-mm` and
`--isaac-release-height-mm` when evaluating a new scene.

## 4. Reproduce the paired mask evaluation

The paired renderer sets the same recorded robot and object states before
capturing operator-present and clean views. It reads the ACT and SmolVLA
rollout archives under `--rollouts-root`.

```bash
"$ISAAC" --no-ros-env isaac/render_occlusion_matrix.py --usd "$USD" \
  --rollouts-root "$SIM_ROOT/data/policy_eval" --smoke --cases cal_rear \
  --out "$RUN/paired_smoke"
```

Use a new output path and omit `--smoke --cases cal_rear` for the full calibrated
render. Install the `analysis` extra for the plots.

```bash
"$ISAAC" --no-ros-env isaac/render_occlusion_matrix.py --usd "$USD" \
  --rollouts-root "$SIM_ROOT/data/policy_eval" --out "$RUN/paired"
python isaac/calibrate_flash_aloha.py --render "$RUN/paired" \
  --out "$RUN/calibration" --model "$MODEL"
python scripts/tune_flash_aloha.py --render "$RUN/paired" \
  --config "$RUN/calibration/masking.yaml" --cases cal_rear \
  --out "$RUN/calibration/masking.tuned.yaml" --report "$RUN/tuning.json"
python isaac/analyze_flash_aloha.py --render "$RUN/paired" \
  --config "$RUN/calibration/masking.tuned.yaml" --out "$RUN/analysis" --save-masks
python isaac/verify_flash_aloha_parity.py --render "$RUN/paired" \
  --config "$RUN/calibration/masking.tuned.yaml" --out "$RUN/parity.json"
```

Report operator coverage alongside retained task pixels. The renderer measures
visibility under a fixed state. Physics collection evaluates lift, contact, and
placement in the simulator. [Archived results](validation.md)
