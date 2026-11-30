#!/usr/bin/env python3
"""Run collection.mujoco from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occlusion_masking.collection.mujoco import main
from occlusion_masking.control.pick_place import rollout, start_and_finish_joints
from occlusion_masking.simulation.mujoco import (
    CAMERAS, CUBE_HALF, REFERENCE_CONTRACT, ROOT, SIM_PROJECT, SUBSTEPS,
    CollectionContract, Replay, build_scene, write_projection_config,
)
from occlusion_masking.simulation.visibility import OPERATOR_GROUP


if __name__ == "__main__":
    main()
