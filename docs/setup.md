English | [简体中文](setup.zh-CN.md)

Use this setup to run the CPU masking and LeRobot workflow in an isolated
environment. The reference host uses Ubuntu 22.04.5 LTS and Python 3.10.
For physical devices and the demonstration recorder, follow the
[real-robot setup](real-robot.md#1-prepare-the-environment).

## 1. Create a project environment

From the checkout root, check that Python 3.10 is available and activate an
isolated environment.

```bash
python3.10 --version
python3.10 -m venv .venv
source .venv/bin/activate
python -c 'import sys; print(sys.executable)'
```

The interpreter path should be under `.venv/bin/`. If you already have a project
environment with the required versions, activate it and use its `python -m pip`.
For CPU-only PyTorch, install the matched wheels before installing the project
extras. The CI job uses Torch 2.10.0 and TorchVision 0.25.0.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0 torchvision==0.25.0
```

Install the project and test dependencies in the active environment. The
version check prints `0.4.4`.

```bash
python -m pip install -e '.[test,lerobot]'
python -c 'from importlib.metadata import version; print(version("lerobot"))'
```

## 2. Select dependencies for your workflow

| Workflow | Dependency or runtime |
| --- | --- |
| Fixed-region mask on in-memory RGB | `python -m pip install -e .` |
| Calibrated FK projection on in-memory RGB | `python -m pip install -e '.[sim]'` and the matching MJCF and camera calibration |
| LeRobot v3 videos and dataset validation | `python -m pip install -e '.[lerobot]'` |
| MuJoCo headless collection and evaluation | `python -m pip install -e '.[sim,lerobot]'`, robot assets, and an EGL renderer |
| Local ACT or SmolVLA training | `python -m pip install -e '.[lerobot]'` and the recipe's device and model cache |
| Paired render metrics and figures | `python -m pip install -e '.[sim,analysis]'` |
| Synthetic policy diagnostic | `python -m pip install -e '.[bench]'` |
| Isaac Sim capture and paired rendering | Isaac Sim 6.1 launcher and an NVIDIA RTX device |

Use `--video-backend pyav` for Flash preview and export on a CPU host where
TorchCodec cannot load compatible FFmpeg libraries. The simulator dataset
verifier uses TorchCodec for native random-access reads and PyAV to decode all
video frames. Isaac Sim recording also uses the `ffmpeg` executable with FFV1.
Keep the Python 3.10 environment for host tools and use Isaac's bundled Python
for capture. [Simulation inputs](simulation.md)

MuJoCo rollout video encoding needs FFmpeg with `libx264`. The Isaac launcher
starts the policy server in the active host environment and starts scene
evaluation with Isaac's Python. Keep a free loopback port. The launcher uses
`127.0.0.1:8775` by default and accepts `--port` to select another one.
[Policy execution](architecture.md#policy-execution)

### Check Bus Table deployment dependencies

Install the MuJoCo and LeRobot extras in the active environment. Run the
checks below from the checkout root. The Python line prints the package
versions and CUDA availability. The FFmpeg help should name the `libx264`
encoder. `ffprobe` is used to verify saved frame counts.

```bash
python -m pip install -e '.[sim,lerobot]'
python -c 'from importlib.metadata import version; import torch; print(version("mujoco"), version("lerobot"), torch.cuda.is_available())'
ffmpeg -hide_banner -h encoder=libx264
ffprobe -version
python scripts/deploy_bus_table.py --help
```

For a CUDA run, use the CUDA build of PyTorch in this environment and check
that the Python line prints `True`. Prepare the scene assets and the
checkpoint's model cache before starting an offline rollout.
[Deployment inputs and commands](deployment-trace-viewer.md#3-record-a-bus-table-episode-and-watch-it-live)

## 3. Run regression tests

From the checkout root, use the active environment.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  python -m pytest -q -p no:cacheprovider
python scripts/prepare_lerobot.py --help
node --test tests/test_deployment_timeline.mjs
```

With the `lerobot` extra, the Python suite writes and reads a temporary
native Dataset v3.0. The Node.js command tests the viewer's timeline
projection. Data and generated artifacts belong under `data/` or in an
external run directory. [What the tests cover](validation.md)
