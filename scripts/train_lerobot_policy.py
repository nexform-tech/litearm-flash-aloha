#!/usr/bin/env python3
"""Run training.lerobot from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.training.lerobot import (
    export_metrics, main, train,
)


if __name__ == "__main__":
    main()
