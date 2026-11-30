import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_simready_usd.py"


def load_converter():
    spec = importlib.util.spec_from_file_location("convert_simready_usd", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_world_points_apply_row_vector_rotation_and_translation():
    converter = load_converter()
    yaw = np.pi / 2.0
    cosine, sine = np.cos(yaw), np.sin(yaw)
    # Gf.Matrix4d is row-vector: translation lives in the last row.
    transform = np.array([
        [cosine, sine, 0.0, 0.0],
        [-sine, cosine, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 2.0, 3.0, 1.0],
    ])
    points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(
        converter.world_points(points, transform),
        np.array([[1.0, 3.0, 3.0], [0.0, 2.0, 3.0]]),
    )


def test_world_points_reject_wrong_shapes():
    converter = load_converter()
    with np.testing.assert_raises_regex(ValueError, "N, 3"):
        converter.world_points(np.zeros((2, 2)), np.eye(4))
    with np.testing.assert_raises_regex(ValueError, "4 x 4"):
        converter.world_points(np.zeros((2, 3)), np.eye(3))
