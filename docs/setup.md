English | [简体中文](setup.zh-CN.md)

Use this setup to run the CPU masking and LeRobot workflow in an isolated
environment. The reference host uses Ubuntu 22.04.5 LTS and Python 3.10.

## 1. Create a project environment

From the checkout root, check that Python 3.10 is available and install the
project and CPU test dependencies.

```bash
python3.10 --version
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,lerobot]'
python -c 'from importlib.metadata import version; print(version("lerobot"))'
```

The last command prints `0.4.4`. For a CPU-only PyTorch installation, install the
matched CPU wheels in the environment before installing the project extras.
The CI job uses Torch 2.10.0 and TorchVision 0.25.0.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0 torchvision==0.25.0
```

## 2. Select simulation or analysis dependencies

| Workflow | Dependency or runtime |
| --- | --- |
| Fixed-region mask on in-memory RGB | `python -m pip install -e .` |
| LeRobot v3 videos and dataset validation | `python -m pip install -e '.[lerobot]'` |
| MuJoCo FK and headless collection | `python -m pip install -e '.[sim,lerobot]'` |
| Paired render metrics and figures | `python -m pip install -e '.[sim,analysis]'` |
| Synthetic policy diagnostic | `python -m pip install -e '.[bench]'` |
| Isaac Sim capture and paired rendering | Isaac Sim 6.1 launcher and an NVIDIA RTX device |

Use `--video-backend pyav` for Flash preview and export on a CPU host where
TorchCodec cannot load compatible FFmpeg libraries. The simulator dataset
verifier uses TorchCodec for native random-access reads and PyAV to decode all
video frames. Isaac Sim recording also uses the `ffmpeg` executable with FFV1.
Keep the Python 3.10 environment for host tools and use Isaac's bundled Python
for capture. [Simulation inputs](simulation.md)

## 3. Run regression tests

From the checkout root, use the active environment.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  python -m pytest -q -p no:cacheprovider
python scripts/prepare_lerobot.py --help
```

With the `lerobot` extra, the suite writes and reads a temporary native Dataset
v3.0. Data and generated artifacts belong under `data/` or in an external run
directory. [What the tests cover](validation.md)
