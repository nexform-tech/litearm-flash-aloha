English | [简体中文](simulation.zh-CN.md)

This guide runs the scripted LiteArm red-cube task and the paired occlusion
rendering workflow. The collectors preserve traces, camera recordings, and the
spatial train/test split so that each dataset can be audited. The last section
describes the seeded MuJoCo bus-table scene for tableware clearing.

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

## 5. Reset and run a bus-table pilot

Run from the checkout root with the `sim` extra installed. Use the combined
LiteArm and LiteGrip MJCF and a converted SimReady asset directory. The
directory contains one `manifest.json` per asset and the referenced OBJ files.

```bash
mkdir -p data
BUS_RUN=$(mktemp -d "$PWD/data/bus_table.XXXXXXXX")
BUS_ASSETS="$PWD/data/bus_table_scene_20261127_rim/assets"
python scripts/preview_bus_table_scene.py \
  --asset-root "$BUS_ASSETS" --seed 13 --out "$BUS_RUN/reset"
python scripts/run_bus_table_pilot.py \
  --asset-root "$BUS_ASSETS" --seed 13 --video --out "$BUS_RUN/pilot"
```

`scene_montage.png` shows the four cameras. `preview.json` records the seed,
accepted XY and yaw, basket pose, scaled dimensions, and starting `qpos`.
The pilot writes `summary.json`, `trace.json`, and a 60 FPS video with
`--video`. Pass `--object plate`, `--object bowl` or `--object mug` to test
one rim pickup. If the local checkouts use different paths, pass
`--robot-xml` and the trusted local IK module through `--kinematics`.

Build a fresh asset cache with `scripts/convert_simready_usd.py` and the
pinned `assets` entries. The D00637 vessel and bowl retain 29 and 66
source collision parts respectively. The mug keeps its visual mesh
and uses a simulated shell made of a bottom, 24 wall sectors and a
separate handle. Its nominal inner opening is 48 mm across. The preview
uses solid materials.
[Scene configuration](../configs/bus_table_scene.json) · [D00637 source](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/blob/69a87329036cec0440403351c12230970c4e67d8/D00637/simready_usd/D00637.usd)

The table surface is at world Z = 0.140 m. The fixed basket is centered at
(0.303, 0.132) m, with a 269 × 217 mm footprint and a 70 mm rim. The plate,
bowl, mug, and spoon start upright on the Y-negative side. Each seed samples
XY and yaw from the following ranges, then checks the full rotated footprints.
The sampler preserves a 22 mm gap between items and an 18 mm table-edge
margin. It rejects the whole draw when any constraint fails, with a limit of
256 attempts.

| Item | Scaled size in mm (X × Y × Z) | Candidate X (m) | Candidate Y (m) | Yaw (degrees) | Grip and approach jaw gap |
| --- | --- | --- | --- | --- | --- |
| Double-eared vessel (plate) | 127 × 89 × 54 | 0.342 to 0.376 | −0.232 to −0.204 | −40 to −20 | Pinch one rim section, 28 mm |
| Bowl | 76 × 76 × 37 | 0.224 to 0.272 | −0.087 to −0.059 | −30 to 14 | Pinch one rim section, 28 mm |
| Mug | 52 × 78 × 66 | 0.351 to 0.399 | −0.079 to −0.055 | −123 to −99 | Pinch one rim section, 26 mm |
| Spoon | 141 × 36 × 14 | 0.179 to 0.229 | −0.266 to −0.212 | −92 to −72 | Pinch the middle of the handle, 32 mm |

For each vessel the inner pad enters the opening and the outer pad closes
onto the same rim section from outside. The grasp check records both pad
centers relative to that wall, the actual contact points, and the depth
of the inner pad tip below the rim. It requires at least 5 mm of
insertion. The fields `gripper_opening_m` and `approach_slide_m` describe
each finger's inward travel from fully open.

For each episode, call `sample_layout(config, assets["sizes_m"], seed)` and
`reset_scene(model, data, config, layout)` from
`occlusion_masking.simulation.bus_table`. Reuse the compiled model from
`build_scene_xml`. Hold the reset arm and gripper targets while the physics
settles, then read object poses and targets. Store the seed and accepted poses
with each episode, and use separate seed lists for train, validation, and
closed-loop evaluation.

Each `<object>_grasp` site is defined in the object frame. Its position
represents the midpoint between the pads, site +Y is the jaw axis, and site +Z
points in the approach direction. Read `site.xpos` and `site.xmat` after
`mj_forward`. For this MJCF, the IK target for the robot `tcp` is
`site.xpos - 0.096735 * site.xmat.reshape(3, 3)[:, 2]`. The pilot aligns
40 mm above the grasp target and uses 45 mm for the mug. The four
`<object>_release` sites use the same pad convention in the basket. The
plate, bowl, mug and spoon release 16, 24, 23 and 26 mm above the basket
floor. The pads leave each vessel from above after opening.

The pilot pre-closes the gripper in the descent and uses the shared quintic
retimer through the lift, carry and lowering waypoints. It limits each arm
joint to 2.05 rad/s and 8.0 rad/s² in the commands. Lifting requires at
least 0.8 N on each pad for 24 ms. The rim pickups add bounded gripper
effort at the end of closure and during transport. Retreat follows 24 ms
clear of pad contact at the 0.10 N detection threshold. The episode passes when all
selected objects are supported by the basket floor, have their +Z axis
above horizontal, and stay within 0.5 mm and 1° of pose drift for 120 ms.
[Scene implementation](../src/occlusion_masking/simulation/bus_table.py) · [Pilot controller](../src/occlusion_masking/control/bus_table.py)
