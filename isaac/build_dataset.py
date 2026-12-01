#!/usr/bin/env python3
"""Compatibility launcher for :mod:`simulation.isaac.build_dataset`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simulation.isaac import build_dataset as _module

sys.modules[__name__] = _module
