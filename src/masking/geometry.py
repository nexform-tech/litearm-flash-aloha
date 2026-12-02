"""Camera, rigid-transform and simple arm kinematics.

The module deliberately keeps the math small and explicit:

* transforms are 4x4 homogeneous matrices, ``T_a_b`` meaning "pose of frame b in
  frame a" (the same convention as the Flash ALOHA masking implementation);
* cameras use the OpenCV pinhole convention (+z forward, +x right, +y down);
* the built-in :class:`PlanarArm` is a 2-link arm on the table plane, enough to
  exercise FK-based masks without a URDF;
* :class:`UrdfArm` is an optional PyKDL backend for real robots.

Everything is NumPy only; PyKDL is imported lazily.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Rigid transforms
# --------------------------------------------------------------------------- #
def make_transform(rotation: np.ndarray | None = None,
                   translation: Sequence[float] | None = None) -> np.ndarray:
    """Build a 4x4 homogeneous transform from a 3x3 rotation and a translation."""
    T = np.eye(4, dtype=np.float64)
    if rotation is not None:
        R = np.asarray(rotation, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError(f"rotation must be 3x3, got {R.shape}")
        T[:3, :3] = R
    if translation is not None:
        t = np.asarray(translation, dtype=np.float64).reshape(3)
        T[:3, 3] = t
    return T


def transform_inverse(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform (uses the rigid structure, not a general inverse)."""
    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to an (N, 3) array of points."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(T, dtype=np.float64)
    return p @ T[:3, :3].T + T[:3, 3]


def rotation_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Camera:
    """Pinhole camera.

    Parameters
    ----------
    K:
        3x3 intrinsics at ``(width, height)``.
    width, height:
        Calibration image size in pixels.
    T_world_camera:
        4x4 pose of the camera frame in the world frame.
    name:
        Optional name, used by configs.
    """

    K: np.ndarray
    width: int
    height: int
    T_world_camera: np.ndarray = field(default_factory=lambda: np.eye(4))
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "K", np.asarray(self.K, dtype=np.float64).reshape(3, 3))
        object.__setattr__(self, "T_world_camera",
                           np.asarray(self.T_world_camera, dtype=np.float64).reshape(4, 4))
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera width/height must be positive")

    @property
    def T_camera_world(self) -> np.ndarray:
        return transform_inverse(self.T_world_camera)

    def scaled(self, width: int, height: int) -> "Camera":
        """Return the same camera with intrinsics rescaled to a new image size.

        This assumes a plain resize (no letterbox); the principal point is scaled
        the same way as the focal lengths, which is what policy preprocessing does.
        """
        sx, sy = width / self.width, height / self.height
        S = np.diag([sx, sy, 1.0])
        return Camera(K=S @ self.K, width=int(width), height=int(height),
                      T_world_camera=self.T_world_camera.copy(), name=self.name)

    def project(self, points_world: np.ndarray, z_eps: float = 1e-3,
                pixel_limit: float | None = None) -> np.ndarray:
        """Project world points (N, 3) to continuous pixel coordinates (N, 2).

        Points with ``z < z_eps`` are clamped to ``z_eps`` so a polygon that
        crosses behind the camera still fills its visible part (same trick as
        Flash ALOHA's ``project``).
        """
        p = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pc = transform_points(self.T_camera_world, p)
        z = np.maximum(pc[:, 2], z_eps)
        u = self.K[0, 0] * pc[:, 0] / z + self.K[0, 1] * pc[:, 1] / z + self.K[0, 2]
        v = self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]
        uv = np.stack([u, v], axis=1)
        if pixel_limit is not None:
            uv = np.clip(uv, -pixel_limit, pixel_limit)
        return uv

    def project_polygon(self, corners_world: np.ndarray,
                        pixel_limit: float | None = 3000.0) -> np.ndarray:
        """Project a polygon to int32 pixels (N, 2), suitable for ``cv2.fillPoly``."""
        uv = self.project(corners_world, pixel_limit=pixel_limit)
        return np.round(uv).astype(np.int32)

    def contains(self, points_world: np.ndarray, margin: int = 0) -> np.ndarray:
        """Boolean mask: which world points project inside the image."""
        p = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pc = transform_points(self.T_camera_world, p)
        uv = self.project(p)
        return ((pc[:, 2] > EPS)
                & (uv[:, 0] >= -margin) & (uv[:, 0] <= self.width - 1 + margin)
                & (uv[:, 1] >= -margin) & (uv[:, 1] <= self.height - 1 + margin))


def scale_intrinsics(K: np.ndarray, from_size: tuple[int, int],
                     to_size: tuple[int, int]) -> np.ndarray:
    """Rescale a 3x3 intrinsic matrix for a plain image resize."""
    fw, fh = from_size
    tw, th = to_size
    S = np.diag([tw / fw, th / fh, 1.0])
    return S @ np.asarray(K, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Arm models
# --------------------------------------------------------------------------- #
class PlanarArm:
    """A 2-link planar arm on the table (z = 0), used by the synthetic benchmark.

    Joint angles are ``(q1, q2)`` in radians; q2 is relative to link 1.
    """

    def __init__(self, base: Sequence[float] = (0.0, -0.24),
                 link1: float = 0.20, link2: float = 0.20):
        self.base = np.asarray(base, dtype=np.float64).reshape(2)
        self.link1 = float(link1)
        self.link2 = float(link2)

    @property
    def reach(self) -> float:
        return self.link1 + self.link2

    def forward(self, q: Sequence[float]) -> dict[str, np.ndarray]:
        q1, q2 = float(q[0]), float(q[1])
        elbow = self.base + self.link1 * np.array([np.cos(q1), np.sin(q1)])
        ee = elbow + self.link2 * np.array([np.cos(q1 + q2), np.sin(q1 + q2)])
        return {
            "base": np.array([self.base[0], self.base[1], 0.0]),
            "elbow": np.array([elbow[0], elbow[1], 0.0]),
            "end_effector": np.array([ee[0], ee[1], 0.0]),
            "angle": np.array([q1 + q2]),
        }

    def end_effector(self, q: Sequence[float]) -> np.ndarray:
        return self.forward(q)["end_effector"]

    def link_position(self, q: Sequence[float], link: str = "end_effector") -> np.ndarray:
        if link not in ("base", "elbow", "end_effector", "wrist"):
            raise ValueError(f"unknown link {link!r}")
        link = "end_effector" if link == "wrist" else link
        return self.forward(q)[link]

    def inverse(self, target_xy: Sequence[float], elbow: str = "up") -> np.ndarray:
        """2-link IK; returns ``(q1, q2)``. Raises if the target is out of reach."""
        target = np.asarray(target_xy, dtype=np.float64).reshape(2)
        d = target - self.base
        r = float(np.linalg.norm(d))
        r_min, r_max = abs(self.link1 - self.link2) + 1e-6, self.reach - 1e-6
        if not (r_min <= r <= r_max):
            raise ValueError(f"target {target} is out of reach (r={r:.3f}, "
                             f"reach=[{r_min:.3f}, {r_max:.3f}])")
        cos_q2 = (r * r - self.link1 ** 2 - self.link2 ** 2) / (2 * self.link1 * self.link2)
        cos_q2 = float(np.clip(cos_q2, -1.0, 1.0))
        q2 = np.arccos(cos_q2)
        if elbow == "down":
            q2 = -q2
        q1 = np.arctan2(d[1], d[0]) - np.arctan2(
            self.link2 * np.sin(q2), self.link1 + self.link2 * np.cos(q2))
        return np.array([q1, q2], dtype=np.float64)


class UrdfArm:
    """Optional PyKDL-based FK for a serial URDF chain.

    Requires ``PyKDL``, ``kdl_parser_py`` and ``urdf_parser_py``; these are not
    project dependencies because the synthetic benchmark does not need them.
    """

    def __init__(self, urdf_path: str | Path, base_link: str, ee_link: str,
                 joint_names: Sequence[str] | None = None):
        try:
            import PyKDL  # noqa: F401
            from kdl_parser_py.urdf import treeFromUrdfModel
            from urdf_parser_py.urdf import URDF
        except ImportError as exc:  # pragma: no cover - optional backend
            raise ImportError(
                "UrdfArm needs PyKDL, kdl_parser_py and urdf_parser_py. "
                "Install them or use PlanarArm."
            ) from exc
        self._PyKDL = PyKDL
        self.urdf_path = Path(urdf_path)
        robot = URDF.from_xml_file(str(urdf_path))
        ok, tree = treeFromUrdfModel(robot)
        if not ok:
            raise ValueError(f"failed to parse {urdf_path} into a KDL tree")
        self._chain = tree.getChain(base_link, ee_link)
        self._joint_names = list(joint_names) if joint_names else None

    def _joint_array(self, q: Sequence[float]):
        PyKDL = self._PyKDL
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if self._joint_names is not None:
            if q.size != len(self._joint_names):
                raise ValueError(f"expected {len(self._joint_names)} joints, got {q.size}")
            values = q
        else:
            values = q[: self._chain.getNrOfJoints()]
        arr = PyKDL.JntArray(values.size)
        for i, value in enumerate(values):
            arr[i] = float(value)
        return arr

    def end_effector(self, q: Sequence[float]) -> np.ndarray:
        PyKDL = self._PyKDL
        frame = PyKDL.Frame()
        solver = PyKDL.ChainFkSolverPos_recursive(self._chain)
        if solver.JntToCart(self._joint_array(q), frame) < 0:
            raise ValueError("PyKDL forward kinematics failed")
        return np.array([frame.p[0], frame.p[1], frame.p[2]], dtype=np.float64)

    def link_position(self, q: Sequence[float], link: str = "end_effector") -> np.ndarray:
        if link not in ("end_effector", "wrist"):
            raise ValueError("UrdfArm only exposes the end-effector position")
        return self.end_effector(q)


def fibonacci_sphere(n: int = 512) -> np.ndarray:
    """Deterministic, roughly uniform points on the unit sphere."""
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def sphere_visibility_fraction(camera: Camera, center: Sequence[float],
                               radius: float, n: int = 512) -> float:
    """Fraction of a sphere's surface points that project inside the image.

    Used by the camera-placement experiment: a hand modelled as a sphere at the
    end-effector is visible only when the camera is behind it.
    """
    points = fibonacci_sphere(n) * float(radius) + np.asarray(center, dtype=np.float64)
    return float(camera.contains(points).mean())
