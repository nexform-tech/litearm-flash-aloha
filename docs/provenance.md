English | [简体中文](provenance.zh-CN.md)

These records identify the masking method, the local extraction, and the
dependencies needed to reproduce the simulated runs.

## Masking method

`src/occlusion_masking/flash_aloha.py` and `configs/flash_aloha_litearm/` adapt
the Flash ALOHA strategy format and projection conventions to a single
LiteArm. The upstream snapshot is `aec35bb7d29bf16fe360fd5abe71f976356b5a24`.
The upstream MIT notice applies to upstream material. [Project and paper](https://johnyao93.github.io/flash-aloha/) · [Upstream source](https://github.com/JohnYao93/flash-aloha/tree/aec35bb7d29bf16fe360fd5abe71f976356b5a24) · [MIT notice](../licenses/flash-aloha-MIT.txt)

## Upstream source checkout

The `upstream/flash-aloha/` submodule pins the same official commit already
used as the masking reference. From the repository root, fetch that version
and check the recorded commit.

```bash
git submodule update --init -- upstream/flash-aloha
git -C upstream/flash-aloha rev-parse --short HEAD
```

The command reports `aec35bb`. Read the upstream README from that directory.
Use a separate Python environment when running upstream tools. Upstream
vendored components carry their own license terms. [Upstream README](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md)

## Compare the workflows

| Aspect | Official Flash ALOHA | LiteArm workflow |
| --- | --- | --- |
| Robots and capture | Hand-guided ARX L5 or Trossen_L5, with single-arm and bimanual recipes | LiteArm and LiteGrip simulation in MuJoCo and Isaac Sim. The masking CLI processes local recordings in LeRobot v3 format |
| Episode format | Control rows in `control.zarr` reference exact frames in independently recorded camera MP4 streams | Native LeRobot v3 with Parquet rows, camera videos, and named state and action. The separate masked export encodes H.264 |
| Mask geometry | URDF and PyKDL calculate link poses. YAML defines projected polygons and fixed regions | MuJoCo and MJCF calculate poses for seven named LiteArm joints. `gripper.pos` remains part of the recorded state and action. `full_pose=True` optionally rotates the projected polygon with the link |
| Image order | Resize to the policy image size, apply the mask, then convert channels and scale | Mask the RGB at the saved camera size, then let the policy run its own resize and normalization |
| Policy and execution | ACT and Flow recipes, direct inference that checks the saved mask contract, and action-chunk blending | `FlashTransform` supplies the shared preprocessing for export and inference. Policy comparisons run on a synthetic planar scene and simulation collectors use scripted trajectories |

Both workflows compute the mask from the joint state aligned with each image.
The default projected polygon follows the link translation along base-aligned
axes. The wrist camera transform uses the end-effector pose. Moving a dataset or checkpoint between the workflows requires reconciling the
episode format, camera geometry, named state and action, and preprocessing
order. [Official recording format](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/episode_storage.md) · [Official preprocessing](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/image_preprocessing.md#masking) · [LiteArm masking](masking.md)

## Local extraction

The LiteArm workflows came from the `occlusion-masking` working directory.
This repository carries its source, the Flash simulation calibration, and
compact validation records. The original Chinese reports are under
`docs/evidence/zh-CN/`, and the final simulation datasets are in the local data
archive. Raw captures and simulation assets are available from the original or
upstream workspaces. The private repository uses GitHub issues for team support.
[Archive locations](validation.md#archived-reproduction)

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
