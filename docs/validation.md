English | [简体中文](validation.zh-CN.md)

These checks cover deterministic masking, native LeRobot v3 round trips, and
simulated physics and rendering. Run the CPU suite from the checkout root with
the `test` and `lerobot` extras installed.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider
```

## Repository extraction checks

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

On the original workstation, the full archives are relative to the
`occlusion-masking` checkout. For preprocessing, use
`isaac/outputs/flash_aloha_repro_20261119/`. For scripted physics data, use
`data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/`. The metrics describe the recorded simulator or synthetic scene. A
physical rig requires its own calibration and visibility validation.

## Repeat the synthetic diagnostic

Install the `bench` extra and start a short CPU smoke run from the checkout
root. The four conditions write separate checkpoints and a metrics JSON.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python scripts/run_flash_aloha_policy.py \
  --train 64 --val 4 --test 4 --epochs 1 --out data/flash_diagnostic_smoke
```
