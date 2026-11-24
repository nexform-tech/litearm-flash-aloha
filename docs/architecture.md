English | [简体中文](architecture.zh-CN.md)

The Flash ALOHA pipeline maps synchronized camera images and arm state to masked
RGB for offline training exports and online policy preprocessing.

| Layer | Responsibilities |
| --- | --- |
| `occlusion_masking.flash_aloha` | Validate YAML, project FK link corners, fill polygons, and generate the mask contract |
| `occlusion_masking.lerobot_workflow` | Bind named state and camera features, preview RGB pairs, and write native LeRobot v3 |
| `isaac/` and `flash_aloha_eval.py` | Render paired scenes, derive calibration, and measure operator coverage and retained task pixels |
| `collect_flash_aloha_sim.py` and `collect_flash_aloha.py` | Plan and execute simulated pick-and-place trajectories and capture evidence |
| `experiments.py` and `run_flash_aloha_policy.py` | Compare four masking conditions in the synthetic planar diagnostic |

The masking input is H×W×3 `uint8` RGB and state from the same observation.
`region` uses normalized image coordinates. `project` uses 3D corners in metres,
link FK, and calibrated camera intrinsics and extrinsics. The projection input
is resolved by `joint1.pos` through `joint7.pos`. Degrees are converted to radians
when declared. `gripper.pos` stays in the dataset alongside the seven joints.

Use the same `FlashTransform` and input camera keys before the policy's own image
resizing and normalization at inference. Preserve the saved `flash_contract`
from the export audit and compare it with `transform.contract()`. The contract
includes the selected strategy, calibration file digests, input sizes, joint
unit, and named state order. A mismatch requires review before consuming model
inputs. [Masking guide](masking.md)
