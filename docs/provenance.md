English | [简体中文](provenance.zh-CN.md)

These records identify the masking method, the local extraction, and the
dependencies needed to reproduce the simulated runs.

## Masking method

`src/occlusion_masking/flash_aloha.py` and `configs/flash_aloha_litearm/` adapt
the Flash ALOHA strategy format and projection conventions to a single
LiteArm. The upstream snapshot is `aec35bb7d29bf16fe360fd5abe71f976356b5a24`.
The upstream MIT notice applies to upstream material. [Project and paper](https://johnyao93.github.io/flash-aloha/) · [Upstream source](https://github.com/JohnYao93/flash-aloha/tree/aec35bb7d29bf16fe360fd5abe71f976356b5a24) · [MIT notice](../licenses/flash-aloha-MIT.txt)

## Local extraction

The LiteArm workflows came from the `occlusion-masking` working directory.
This repository carries its source, the Flash simulation calibration, and
compact validation records. The raw captures, full experiment outputs, and
simulation assets live in their original archives or upstream checkouts.
The private repository uses the team support channel through GitHub issues.

## External inputs

| Input | Use |
| --- | --- |
| `litearm-vla-sim` checkout or snapshot | Scene builder, IK, pick-and-place USD, projection MJCF, and rollout archives |
| `mujoco_sim_system` checkout | LiteArm arm MJCF and meshes. Reference commit `0f13d71` |
| `litegrip-mujoco` checkout | LiteGrip MJCF, meshes, and gripper opening constants |
| `lerobot_robot_litearm` checkout | Camera and named feature contract. Reference commit `279ce6b` |
| `lerobot==0.4.4` and MuJoCo 3.15.0 | Native dataset writer and host simulator |

Obtain the assets from an authorized source and follow their accompanying
terms. Pass their locations when running the collectors. The bundled
calibration was computed from paired simulation renders. [Simulation setup](simulation.md)
