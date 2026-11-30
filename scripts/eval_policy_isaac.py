#!/usr/bin/env python3
"""Run inference.isaac_launcher from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.inference.isaac_launcher import main


if __name__ == "__main__":
    main()
