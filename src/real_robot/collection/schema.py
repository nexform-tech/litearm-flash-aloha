"""Validate real-robot LeRobot data before collection acceptance or inference."""

from shared.lerobot import camera_sizes
from ..config import CHANNELS, FPS, HEIGHT, IMAGE_KEYS, WIDTH


def validate_dataset_features(info: dict) -> None:
    features = info["features"]
    for key in ("observation.state", "action"):
        feature = features[key]
        if (feature["dtype"] != "float32" or tuple(feature["shape"]) != (len(CHANNELS),)
                or tuple(feature.get("names") or ()) != CHANNELS):
            raise ValueError(f"{key} must use the named eight-channel LiteArm contract")
    if camera_sizes(features) != dict.fromkeys(IMAGE_KEYS, (WIDTH, HEIGHT)) or info["fps"] != FPS:
        raise ValueError(f"expected front and wrist RGB at {WIDTH}x{HEIGHT} and {FPS} FPS")
    if info["robot_type"] != "litearm_grip_camera":
        raise ValueError("dataset robot_type must be litearm_grip_camera")
