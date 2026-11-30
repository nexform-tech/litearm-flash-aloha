"""Procedural skin mesh for the visual operator in both simulated collectors."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


HAND_PROFILE = "articulated_skin_v1"
SKIN_RGB = (0.70, 0.47, 0.36)
WRIST_ANCHOR = np.array([0.0, -0.137, 0.016])
_SIDES = 24
_THETA = 2 * np.pi * np.arange(_SIDES) / _SIDES
_COS = np.cos(_THETA)[None, :, None]
_SIN = np.sin(_THETA)[None, :, None]

# Cross sections from the wrist to the knuckles, in metres.
_PALM_Y = np.array([-.151, -.143, -.131, -.117, -.104, -.093, -.081, -.068, -.055, -.045, -.037, -.030, -.025])
_PALM_Z = np.array([.016, .016, .016, .015, .012, .013, .017, .021, .024, .024, .025, .025, .025])
_PALM_WIDTH = np.array([.023, .024, .023, .021, .020, .022, .026, .032, .036, .038, .037, .033, .025])
_PALM_DEPTH = np.array([.015, .015, .013, .011, .010, .011, .014, .016, .015, .014, .012, .009, .006])

# Index, middle, ring, little, thumb. Origins, length, and base radius are
# metres. Spread is measured from the palm's +Y axis towards +X.
_DIGIT_BASE = np.array([[-.026, -.040, .023], [-.009, -.035, .025], [.010, -.036, .025],
                        [.027, -.044, .024], [-.029, -.071, .024]])
_DIGIT_LENGTH = np.array([.064, .073, .068, .054, .050])
_DIGIT_RADIUS = np.array([.0083, .0089, .0082, .0071, .0106])
_SPREAD_OPEN = np.array([-8., -2., 5., 13., -57.])
_SPREAD_CLOSED = np.array([-3., -1., 4., 9., 12.])
_RING_FRACTION = np.array([0., .10, .21, .33, .43, .52, .62, .73, .82, .89, .95, .988])
_RADIUS_PROFILE = np.array([1.05, 1.02, .95, .94, .97, .90, .84, .85, .82, .71, .55, .29])


def _tube(centres, side, normal, width, depth):
    rings = (centres[:, None] + width[:, None, None] * _COS * side[:, None]
             + depth[:, None, None] * _SIN * normal[:, None])
    return rings.reshape(-1, 3)


def _tube_faces(n, offset):
    rings = np.arange(n * _SIDES, dtype=np.int32).reshape(n, _SIDES) + offset
    following = np.roll(rings, -1, axis=1)
    sides = np.column_stack((rings[:-1].ravel(), rings[1:].ravel(), following[1:].ravel()))
    sides_other = np.column_stack((rings[:-1].ravel(), following[1:].ravel(), following[:-1].ravel()))
    start, end = offset + n * _SIDES, offset + n * _SIDES + 1
    wrist = np.column_stack((np.full(_SIDES, start), rings[0], following[0]))
    tip = np.column_stack((np.full(_SIDES, end), following[-1], rings[-1]))
    return np.vstack((sides, sides_other, wrist, tip)).astype(np.int32)


@lru_cache(maxsize=1)
def hand_faces() -> np.ndarray:
    """Return the fixed triangle topology of the wrist, palm and five digits."""
    offset = 0
    faces = []
    for rings in (len(_PALM_Y), *([len(_RING_FRACTION)] * len(_DIGIT_BASE))):
        faces.append(_tube_faces(rings, offset))
        offset += rings * _SIDES + 2
    return np.vstack(faces)


def _palm_vertices():
    centres = np.column_stack((np.zeros_like(_PALM_Y), _PALM_Y, _PALM_Z))
    side = np.broadcast_to([1.0, 0.0, 0.0], centres.shape)
    normal = np.broadcast_to([0.0, 0.0, 1.0], centres.shape)
    rings = _tube(centres, side, normal, _PALM_WIDTH, _PALM_DEPTH)
    # A rounded thenar pad and a slight arch across the knuckles.
    pad = np.exp(-((_PALM_Y + .064) / .024) ** 2)[:, None]
    thumb_side = np.maximum(0, -np.cos(_THETA)) ** 2
    rings[:, 2] += (0.004 * pad * thumb_side * np.maximum(0, np.sin(_THETA))).ravel()
    return np.vstack((rings, centres[0], centres[-1] + [0, .005, 0]))


_PALM_VERTICES = _palm_vertices()


def hand_surface(opening: float) -> tuple[np.ndarray, np.ndarray]:
    """Pose the skin and its normals from the normalized, measured jaw opening."""
    if not np.isfinite(opening):
        raise ValueError("hand opening must be finite")
    closing = 1.0 - float(np.clip(opening, 0.0, 1.0))
    spread = np.deg2rad(_SPREAD_OPEN + closing * (_SPREAD_CLOSED - _SPREAD_OPEN))
    along = np.column_stack((np.sin(spread), np.cos(spread), np.zeros_like(spread)))
    sideways = np.column_stack((np.cos(spread), -np.sin(spread), np.zeros_like(spread)))
    fractions = np.r_[_RING_FRACTION, 1.0]
    # Smoothly spread flexion across the metacarpophalangeal and
    # interphalangeal joints. Each finger has a continuous curved surface.
    open_flex = np.array([19., 27., 35., 48., 56.])
    closed_flex = np.array([46., 63., 110., 140., 157.])
    flex_knots = np.array([0., .26, .56, .80, 1.0])
    flex = open_flex + closing * (closed_flex - open_flex)
    advance = np.deg2rad(np.interp((fractions[1:] + fractions[:-1]) / 2, flex_knots, flex))
    ring_angle = np.deg2rad(np.interp(_RING_FRACTION, flex_knots, flex))
    vertices = [_PALM_VERTICES]
    for i, base in enumerate(_DIGIT_BASE):
        if i == 4:
            # The thumb moves across the palm as the other fingers curl.
            thumb_flex = np.array([12., 17., 28., 48., 59.]) + closing * np.array([10., 19., 26., 30., 38.])
            advance = np.deg2rad(np.interp((fractions[1:] + fractions[:-1]) / 2, flex_knots, thumb_flex))
            ring_angle = np.deg2rad(np.interp(_RING_FRACTION, flex_knots, thumb_flex))
        direction = np.cos(advance)[:, None] * along[i] + np.sin(advance)[:, None] * [0, 0, 1]
        shifted = np.cumsum(np.diff(fractions)[:, None] * _DIGIT_LENGTH[i] * direction, axis=0)
        centres = base + np.vstack(([0., 0., 0.], shifted))
        sides = np.broadcast_to(sideways[i], (len(ring_angle), 3))
        normals = -np.sin(ring_angle)[:, None] * along[i] + np.cos(ring_angle)[:, None] * [0, 0, 1]
        widths = _DIGIT_RADIUS[i] * _RADIUS_PROFILE
        vertices.append(np.vstack((_tube(centres[:-1], sides, normals, widths, .81 * widths), base, centres[-1])))
    points = np.vstack(vertices)
    faces = hand_faces()
    a, b, c = points[faces].transpose(1, 0, 2)
    area_normals = np.cross(b - a, c - a)
    normal_sum = np.column_stack([
        np.bincount(faces.ravel(), weights=np.repeat(axis, 3), minlength=len(points))
        for axis in area_normals.T
    ])
    normals = normal_sum / np.linalg.norm(normal_sum, axis=1, keepdims=True)
    return points, normals
