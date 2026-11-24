English | [简体中文](masking.zh-CN.md)

Use Flash ALOHA to remove a repeatable image region from both demonstration
frames and policy inputs. Start with a visual preview and check whether the
mask still leaves the object, gripper, and contact area visible.

## 1. Inspect a local dataset

From the checkout root, activate the Python environment with the `lerobot`
extra. Set `SOURCE` to your native LeRobot Dataset v3.0 directory. The example
uses an external directory under `data/` containing `meta/info.json`,
`meta/episodes/`, `data/`, and `videos/`.

```bash
SOURCE="$PWD/data/lerobot_v3"
python scripts/prepare_lerobot.py inspect --root "$SOURCE"
```

Check the names and dimensions of the RGB video features, the frame rate, and
`observation.state`. The example uses `observation.images.front`. Adjust the
camera key in your own region YAML if the camera uses another name.

## 2. Preview and export

```bash
python scripts/prepare_lerobot.py flash --root "$SOURCE" --video-backend pyav \
  --config configs/flash_region_example.yaml --strategy overhead_left_edge \
  --preview-episode 0 --output data/flash_preview
python scripts/prepare_lerobot.py flash --root "$SOURCE" --video-backend pyav \
  --config configs/flash_region_example.yaml --strategy overhead_left_edge \
  --output data/flash_export
```

The preview places source RGB beside masked RGB for each affected camera. Use
fresh output paths. The export keeps the source dataset intact and writes the
training videos and their audit to a new Dataset v3.0. Compare the pixels before
video encoding when testing the transform. Re-encoding can change decoded pixel
values. The audit `meta/occlusion_workflow.json` contains the frame counts, mask
contract, and number of edited RGB frames before encoding.

## 3. Use FK projection for calibrated cameras

Install the `sim` extra. For your rig, provide the calibrated width and height,
RGB keys, intrinsics, transforms `T_cam_base` and `T_ee_camera`, MJCF, and link
names in a mask YAML. Paths are relative to the YAML unless specified as
absolute paths. Use calibration files from trusted sources because the legacy
NumPy calibration format can contain pickled dictionaries.

The bundled `masking.yaml` and `masking.tuned.yaml` under
`configs/flash_aloha_litearm/` describe simulation cameras `flash_overhead` and
`flash_wrist` at 480×360. Change or replace calibration when transferring to
another rig. When using `end_effector_tuned`, pass `--joint-unit rad` or
`--joint-unit deg` according to the dataset and preview the result first.

For inference, apply `FlashTransform` to the same RGB format and aligned state
before resizing and normalization. Compare its contract with the training export
and inspect any difference before using model inputs. Check masking quality on
held-out camera placements and operator positions. [Architecture](architecture.md)
