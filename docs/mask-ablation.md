English | [简体中文](mask-ablation.zh-CN.md)

This report measures whether an algorithmic Flash ALOHA mask on training images
improves a SmolVLA action expert deployed in the same LiteArm scene with no
operator. It is for engineers comparing masking strategies on scripted LiteArm
data, and it records the scenes, datasets, training recipe, deployment
protocol, and evidence of one controlled 2 x 2 experiment.

## 1. Experiment design

The experiment is a 2 x 2 factorial. The factors are the simulator (MuJoCo or
Isaac Sim) and the algorithmic mask (off or on). All four policies train on the
operator-present collection and deploy in the operator-free scene of their own
simulator.

| Cell | Training frames | Simulator | Algorithmic mask |
| --- | --- | --- | --- |
| A | operator present | MuJoCo | off |
| B | operator present with `operator_mask` | MuJoCo | on |
| C | operator present | Isaac Sim | off |
| D | operator present with `operator_mask` | Isaac Sim | on |

The four scenes in this repository are the two simulators crossed with the
operator present or absent. The operator-present scenes supply training data
and the operator-absent scenes supply deployment data; the algorithmic mask is
a transform on top of the operator-present frames, not a replacement scene.

## 2. Scenes and datasets

Both source collections use seed 1123, the `preclose_quintic_v4` trajectory,
the `table_outward` front camera at 640 x 480, 30 frames per second, an
eight-dimensional state and action, and a spatial grid split.

| Scene or dataset | Role | Episodes | Frames | Split |
| --- | --- | ---: | ---: | --- |
| MuJoCo operator present | training source | 240 | 34,778 | train 0:192, test 192:240 |
| MuJoCo operator absent | deployment scene | 240 | 34,778 | test 192:240 |
| Isaac operator present | training source | 80 | 11,708 | train 0:64, test 64:80 |
| Isaac operator absent | deployment scene | 80 | 11,708 | test 64:80 |
| MuJoCo `operator_mask` | cell B training data | 240 | 34,778 | train 0:192, test 192:240 |
| Isaac `operator_mask` | cell D training data | 80 | 11,708 | train 0:64, test 64:80 |

The operator-absent datasets keep every state, action, timestamp, episode
boundary, camera name, and split cell; only the RGB content changes. The
archived source collections are under `data/runs/bulk_20261125.ly90eZgy/`. The
run directory is `data/runs/mask_ablation_20261126.CA6yocWw/`, and
`experiment.json` there is the machine-readable cell list.

## 3. Algorithmic mask

The mask is the Flash ALOHA `FlashTransform` from `src/occlusion_masking/`. It
is computed from the observation's own seven joint values, blackens the masked
pixels, and is applied identically when exporting training frames and when
deploying. The strategy `operator_mask` combines two operations:

- a forward-kinematics projection anchored at the wrist link, with the tuned
  rectangle from `configs/flash_aloha_litearm/` that covers the operator's
  forearm in the front camera;
- a fixed band over the top 42% of the wrist camera, where the operator's
  fingers appear.

The calibration is generated from the MuJoCo scene at 640 x 480, so the front
camera intrinsics, wrist intrinsics, and end-effector transform match the
collection. The mask does not change the recorded state or action.

| Camera | Operator pixels (mean) | Masked fraction | Operator remaining after mask |
| --- | ---: | ---: | ---: |
| `front` | 1.3% | 9.4% | 32% of operator pixels |
| `wrist` | 9.2% | 42.1% | 0% |

The wrist camera carries most of the operator signal and is fully covered. The
front camera leaves a small strip of the hand near the gripper; the tuned
rectangle deliberately stops at the wrist so the gripper and cube keep their
pixels. The preview and coverage panels are under `masking_v2/coverage/`.

## 4. Training recipe

Each policy fine-tunes `lerobot/smolvla_base` with the vision-language backbone
frozen and only the action expert and state projection trained. The base
configuration is rewritten for this dataset before fine-tuning so the saved
checkpoint consumes the eight-dimensional LiteArm state and the two named
cameras; the stock schema (six state values, three cameras) would otherwise
leave the last two joints unnormalized.

| Setting | Value |
| --- | --- |
| Trainable parameters | 99,880,992 of 450,046,176 |
| Steps | 20,000 |
| Batch size | 4 |
| Checkpoint interval | 4,000 steps |
| Seed | 1125 |
| Optimizer | base preset, peak learning rate 1e-4, cosine decay to 2.5e-6 |
| Precision | AMP |
| Chunk size | 50 |
| Image preprocessing | 512 x 512 resize with padding |
| Data augmentation | none |

The four runs use `scripts/train_smolvla_action_expert.py`. Checkpoints are at
4,000, 8,000, 12,000, 16,000, and 20,000 steps, plus `last`. Training uses the
full dataset normalization statistics; the episode selector confines sampling
to the training split but does not recompute statistics on the split.

## 5. Deployment protocol

Each policy deploys in its own simulator's operator-free scene: the same camera
preset, object start positions, table, plate, cube, and physics cadence, with
the operator hidden. The masked cells also apply `operator_mask` at deployment,
using the same calibrated contract as training. The mask is part of the policy
input, not a data-collection property.

MuJoCo runs use `scripts/eval_policy_mujoco.py`: 30 Hz, 40 physics substeps per
action, joint-limit clipping, and 240 steps. Isaac runs use
`isaac/eval_policy.py` with `scripts/serve_policy_tcp.py` in the project
environment; the Isaac Python renders and steps PhysX, and the server applies
the mask and returns an action chunk. Both use 16 executed actions per query,
seed `1125 + episode_index`, and twelve held-out start positions. The flow
matching sampler draws from the global generator, so the seed makes a repeat
exact; a repeated run reproduced step count, lift, and placement error exactly.

The MuJoCo success check requires plate contact, at least 25 mm of lift, less
than 3 mm of final cube drift, an in-plate placement with a 3 mm edge margin,
and a 3.5 mm height tolerance. The Isaac scorer uses the thresholds of the
archived Isaac verifier: at least 25 mm of lift, less than 4 mm of drift,
placement within 45 mm of the plate centre, and a 3.5 mm height tolerance.

## 6. Results

Each cell ran twelve held-out start positions with seed 1125 and sixteen
executed actions per query.

| Simulator | Algorithmic mask | Success | Lift mean (mm) | Place error mean (mm) | Steps mean |
| --- | --- | ---: | ---: | ---: | ---: |
| MuJoCo | off | 11/12 (92%) | 66.5 | 21.5 | 142.3 |
| MuJoCo | on | 12/12 (100%) | 75.5 | 4.8 | 135.4 |
| Isaac | off | 11/12 (92%) | 63.6 | 27.6 | 240.0 |
| Isaac | on | 12/12 (100%) | 72.3 | 9.9 | 240.0 |

The all-rollout means include the single failed grasp in each no-mask cell,
whose cube ends far from the plate. Among successful rollouts the numbers are:

| Simulator | Algorithmic mask | Lift mean, successes (mm) | Place error, successes (mm) |
| --- | --- | ---: | ---: |
| MuJoCo | off | 72.1 | 7.1 |
| MuJoCo | on | 75.5 | 4.8 |
| Isaac | off | 68.9 | 10.0 |
| Isaac | on | 72.3 | 9.9 |

The consistent effect is that the mask removes the grasp failure in both
simulators. Among successful rollouts the lift margin rises by about 3.4 mm in
both, the MuJoCo placement error falls from 7.1 to 4.8 mm, and the Isaac
placement error is essentially unchanged. The MuJoCo masked cell also reaches a
stable placement and retreat in 135 steps instead of 142. The Isaac scorer runs
the full 240-step budget for both cells, so its step count does not separate
them.

The chart is `data/runs/mask_ablation_20261126.CA6yocWw/report/success_rates.svg`.
The per-episode rollout videos, traces, and `result.json` files are under
`data/runs/mask_ablation_20261126.CA6yocWw/eval/`.

## 7. Interpretation and limitations

- The mask is applied at training export and deployment. The no-mask cells do
  not mask at either stage, so the comparison is the full Flash ALOHA contract
  and not a training-only intervention. Both simulators move in the same
  direction: success rises by one rollout and placement error falls by 4-5x.
- In both no-mask cells the single failure is a grasp miss (about 5-6 mm of
  lift); the mask removes it. Among successful rollouts the lift margin rises
  by about 3.4 mm in both simulators. The MuJoCo placement error falls from
  7.1 to 4.8 mm; the Isaac placement error is unchanged at about 10 mm.
- The mask is calibrated on the MuJoCo scene. The Isaac cameras and joint
  conventions match the archived collection, and the same calibration is used
  for both simulators; a different Isaac camera calibration would need a new
  mask contract.
- The mask leaves part of the operator's hand visible in the front camera and
  hides the top 42% of the wrist image. Both are measurable trade-offs of the
  calibrated rectangle and the wrist band, not tuned per episode.
- One training seed per cell and twelve rollouts per cell give coarse
  success-rate resolution. Lift, placement error, and step count carry more
  information than the binary success flag.
- The reported result is a simulated closed-loop deployment. A physical rig
  needs its own camera calibration, operator mask, and safety checks.

## 8. Reproduce

Run from the checkout root with the `lerobot` and `sim` extras. The commands
build the mask calibration and datasets, train missing cells, evaluate every
cell in its operator-free scene, and write the tables.

```bash
RUN=$(mktemp -d "$PWD/data/runs/mask_ablation_20261126.XXXXXXXX")
python scripts/build_algorithmic_mask_config.py config \
  --run data/runs/bulk_20261125.ly90eZgy/mujoco \
  --out "$RUN/masking" --arm-root /home/yd/wl/sim/mujoco_sim_system
python scripts/build_algorithmic_mask_config.py coverage \
  --run data/runs/bulk_20261125.ly90eZgy/mujoco \
  --config "$RUN/masking/algorithmic_masking.yaml" \
  --out "$RUN/masking/coverage" --arm-root /home/yd/wl/sim/mujoco_sim_system
python scripts/build_operator_masked_dataset.py mujoco \
  --run data/runs/bulk_20261125.ly90eZgy/mujoco \
  --out "$RUN/datasets/mujoco_hand_mask" \
  --arm-root /home/yd/wl/sim/mujoco_sim_system \
  --mask-config "$RUN/masking/algorithmic_masking.yaml" \
  --mask-strategy operator_mask
python scripts/prepare_lerobot.py flash \
  --root data/runs/bulk_20261125.ly90eZgy/isaac_v3/lerobot_v3 \
  --video-backend pyav --config "$RUN/masking/algorithmic_masking.yaml" \
  --strategy operator_mask --joint-unit rad \
  --output "$RUN/datasets/isaac_hand_mask/lerobot_v3"
python scripts/run_mask_experiment.py init --run "$RUN" \
  --mask-config "$RUN/masking/algorithmic_masking.yaml"
python scripts/run_mask_experiment.py train --run "$RUN"
python scripts/run_mask_experiment.py eval --run "$RUN" \
  --arm-root /home/yd/wl/sim/mujoco_sim_system --n-action-steps 16 --seed 1125
python scripts/run_mask_experiment.py analyze --run "$RUN"
```

The operator-present collections remain read-only. Each masked dataset and
each rollout writes to a new directory; the tools refuse to overwrite an
existing path.
