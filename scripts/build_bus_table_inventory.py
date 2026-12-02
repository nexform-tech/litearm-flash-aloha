#!/usr/bin/env python3
"""Compatibility launcher for :mod:`simulation.collection.bus_table_inventory`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simulation.collection import bus_table_inventory as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
