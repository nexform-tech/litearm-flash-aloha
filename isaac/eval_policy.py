#!/usr/bin/env python3
"""Compatibility launcher for :mod:`simulation.inference.isaac_worker`."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    runpy.run_module("simulation.inference.isaac_worker", run_name="__main__", alter_sys=True)
else:
    from simulation.inference import isaac_worker as _module

    sys.modules[__name__] = _module
