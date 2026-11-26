#!/usr/bin/env python3
"""Run collection.verify from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.collection.verify import (
    export_isaac, main, recover_isaac, verify,
)


if __name__ == "__main__":
    main()
