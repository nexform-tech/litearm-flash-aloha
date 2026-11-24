"""Background reference used by the synthetic policy diagnostic."""

import numpy as np


def background_reference_inpaint(frame: np.ndarray, mask: np.ndarray,
                                 background: np.ndarray) -> np.ndarray:
    """Replace masked pixels with the static background."""
    frame = np.asarray(frame)
    background = np.asarray(background)
    if frame.shape != background.shape:
        raise ValueError(f"frame/background shape mismatch: {frame.shape} vs {background.shape}")
    out = frame.copy()
    m = np.asarray(mask, dtype=bool)
    out[m] = background[m]
    return out
