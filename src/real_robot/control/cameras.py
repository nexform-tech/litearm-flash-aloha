"""Read atomically paired RGB frames and host arrival times from LeRobot cameras."""

import time

import numpy as np

from ..config import CAMERAS, FPS, HEIGHT, WIDTH, Profile


def camera_configs(profile: Profile) -> dict:
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

    profile.require_cameras()
    return {name: OpenCVCameraConfig(index_or_path=profile.cameras[name], fps=FPS, width=WIDTH, height=HEIGHT)
            for name in CAMERAS}


def read_cameras(cameras: dict) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    images, stamps = {}, {}
    # OpenCVCamera 0.4.4 records perf_counter at the host after converting RGB.
    monotonic_offset = time.monotonic() - time.perf_counter()
    for name in CAMERAS:
        camera = cameras[name]
        with camera.frame_lock:
            image, timestamp = camera.latest_frame, camera.latest_timestamp
        if image is None or image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint8 or timestamp is None:
            raise RuntimeError(f"{name}: missing {WIDTH}x{HEIGHT} RGB frame or timestamp")
        images[name] = image
        stamps[name] = timestamp + monotonic_offset
    return images, stamps
