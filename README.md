English | [简体中文](README.zh-CN.md)

LiteArm Flash ALOHA gives robotics developers a shared RGB masking transform for
single-arm kinesthetic demonstrations and policy inference. It can preview or
export local LeRobot v3 datasets and collect simulation data with LiteArm and
LiteGrip models.

## Quick start

From the checkout root, create an isolated Python 3.10 environment and run a
fixed-region mask on a synthetic RGB image.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python - <<'PY'
import numpy as np
from occlusion_masking import FlashAlohaMasker

camera = 'observation.images.front'
masker = FlashAlohaMasker('overhead_left_edge', 'configs/flash_region_example.yaml')
rgb = np.full((48, 64, 3), 255, dtype=np.uint8)
masked, _ = masker.mask({camera: rgb}, np.empty(0))
print(int(np.count_nonzero(masked[camera][:, :, 0] == 0)))
PY
```

The command prints the number of black pixels. Use the `lerobot` extra for
reading and exporting video datasets. [Setup](docs/setup.md)

## Workflows

- Inspect, preview, and export an existing dataset. [Masking guide](docs/masking.md)
- Generate red-cube pick-and-place data with MuJoCo or Isaac Sim. [Simulation guide](docs/simulation.md)
- Train a local LeRobot policy and evaluate an ACT checkpoint in MuJoCo. [ACT workflow](docs/act-workflow.md)
- Review the RGB and control data contracts. [Architecture](docs/architecture.md)
- Find regression commands and archived results. [Validation](docs/validation.md)
- Find project provenance and upstream license terms. [Provenance](docs/provenance.md)
