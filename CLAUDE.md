# Project rules

## Environment

- Use Ubuntu 22.04 and Python 3.10 for the verified host workflow. Create an isolated environment with `python3.10 -m venv .venv` and activate it with `source .venv/bin/activate`. Install with `python -m pip install -e '.[test]'`. See `docs/setup.md` for the LeRobot, MuJoCo, and analysis extras.
- Use `lerobot==0.4.4` from the `lerobot` extra to write and verify native Dataset v3.0. Use the Isaac Sim launcher for Isaac scripts. The verified Isaac host uses Isaac Sim 6.1 with bundled Python 3.12, an NVIDIA RTX device, and FFmpeg with FFV1. MuJoCo headless recording uses EGL by default. Use the simulator's supported driver and device permissions.

## Layout and verification

- Keep upstream Flash ALOHA in the pinned `upstream/flash-aloha` Git submodule. Use the upstream checkout for reference and its own environment for upstream tools. Keep local adaptations under `src/` and `scripts/`.
- Place the `simulation`, `masking`, `training`, and `shared` packages directly in `src/`. Put acquisition, control, and inference entry points in the matching subpackages of `simulation`. Keep scene and renderer code in `simulation/`. Put image transforms in `masking/`, training and metrics in `training/`, and common LeRobot I/O, policy loading, and trace formats in `shared/`. Host and Isaac launchers import these packages directly.
- Keep `configs/` for tracked workflow settings and simulated calibration and `tests/` for CPU regressions. Use snake_case for Python files and identifiers. Keep operator-facing docs in English and Simplified Chinese pairs under `docs/`.
- Run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider`. Install the `lerobot` extra to enable the native read-back test. Use `nexform`'s `docs-audit.sh` and `standards.sh audit` to check the repository. Run a headless camera and physics pilot before starting a large simulation batch.
- Keep archived inputs and external robot assets read-only. Use fresh run directories under `data/simulation/` or outside the checkout for generated datasets, video, logs, intermediate files, checkpoints, and failed attempts. Keep temporary probes under `/tmp`. Confirm before removing archived or user data.
- Use `meta/occlusion_workflow.json` to identify a completed derived dataset. Keep raw and transformed RGB available for review. Preserve camera names, episode boundaries, timestamps, and full state and action features. Keep the train/deployment mask contract aligned.
- Label synthetic diagnostics, paired renders, and simulator physics evidence with their source. Record each collection's rejected attempts and spatial split. A simulator result only validates the recorded simulator configuration.
