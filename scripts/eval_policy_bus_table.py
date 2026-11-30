#!/usr/bin/env python3
"""Run inference.bus_table from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.inference.bus_table import main


if __name__ == "__main__":
    main()
