#!/usr/bin/env python3
"""Open a local deployment trace with the browser viewer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.inference.trace_viewer import main


if __name__ == "__main__":
    main()
