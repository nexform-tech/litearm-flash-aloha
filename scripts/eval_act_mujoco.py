#!/usr/bin/env python3
"""Run inference.act_mujoco from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.inference.act_mujoco import (
    RolloutConfig, load_scene, main, placement,
)


if __name__ == "__main__":
    main()
