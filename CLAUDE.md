# Project rules

## Environment

- Use Ubuntu 22.04 and Python 3.10 for the verified host workflow. Create an isolated environment with `python3.10 -m venv .venv` and activate it with `source .venv/bin/activate`. Install with `python -m pip install -e '.[test]'`. See `docs/setup.md` for the LeRobot, MuJoCo, and analysis extras.
- Use `lerobot==0.4.4` from the `lerobot` extra to write and verify native Dataset v3.0. Use the Isaac Sim launcher for Isaac scripts. The verified Isaac host uses Isaac Sim 6.1 with bundled Python 3.12, an NVIDIA RTX device, and FFmpeg with FFV1. MuJoCo headless recording uses EGL by default. Use the simulator's supported driver and device permissions.
- The workflows consume files and simulated state. Serial, USB, CAN, physical robot access, and network services are outside the runtime requirements. Package installation needs access to the configured package index.

## Layout and verification

- Keep upstream Flash ALOHA in the pinned `upstream/flash-aloha` Git submodule. Use the upstream checkout for reference and its own environment for upstream tools. Keep local adaptations under `src/` and `scripts/`.
- Organize the host runtime in `src/occlusion_masking/` by workflow. `simulation/` owns scene and camera code, `control/` owns scripted trajectories, `collection/` owns LeRobot I/O and recording, `masking.py` and `flash_aloha.py` own image transforms, `training/` owns jobs and metrics, and `inference/` owns checkpoint loading and rollout entry points. Keep host CLI launchers in `scripts/` and the SDK-specific Isaac Sim scene and launchers in `isaac/`.
- Keep `configs/` for tracked workflow settings and simulated calibration and `tests/` for CPU regressions. Use snake_case for Python files and identifiers. Keep operator-facing docs in English and Simplified Chinese pairs under `docs/`.
- Run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider`. Install the `lerobot` extra to enable the native read-back test. Use `nexform`'s `docs-audit.sh` and `standards.sh audit` to check the repository. Run a headless camera and physics pilot before starting a large simulation batch.
- Keep archived inputs and external robot assets read-only. Use a fresh directory under `data/` or a path outside the checkout for generated datasets, video, logs, intermediate files, checkpoints, and failed attempts. Keep temporary probes under `/tmp`. Confirm before removing archived or user data.
- Use `meta/occlusion_workflow.json` to identify a completed derived dataset. Keep raw and transformed RGB available for review. Preserve camera names, episode boundaries, timestamps, and full state and action features. Keep the train/deployment mask contract aligned.
- Label synthetic diagnostics, paired renders, and simulator physics evidence with their source. Record each collection's rejected attempts and spatial split. A simulator result only validates the recorded simulator configuration.
