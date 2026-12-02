#!/usr/bin/env python3
"""Compatibility launcher for :mod:`simulation.isaac.pick_place_scene`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simulation.isaac import pick_place_scene as _module

sys.modules[__name__] = _module
