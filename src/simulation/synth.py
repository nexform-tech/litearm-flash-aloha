"""Synthetic single-arm tabletop scenes for offline mask/policy experiments.

The renderer is intentionally simple and fully deterministic given a seed:

* top-down pinhole camera over a 0.5 m x 0.5 m table;
* a 2-link arm with a parallel-jaw gripper;
* a red target, a green distractor, and an operator (hand at the end-effector,
  forearm + torso entering from the target side).

The operator's forearm/torso side is correlated with the target side.  That is a
*controlled shortcut*: it lets the benchmark measure whether a policy leans on
the demonstrator instead of the task object, which is exactly the failure mode
masking is meant to remove.  It is a diagnostic, not a claim about any real
dataset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from masking.geometry import Camera, PlanarArm, make_transform


# BGR colours
TABLE = (205, 214, 222)
TABLE_DARK = (188, 198, 208)
TARGET = (45, 45, 220)       # red
DISTRACTOR = (70, 180, 70)   # green
ROBOT = (190, 120, 55)       # blue-ish
GRIPPER = (70, 70, 70)       # dark grey
SKIN = (145, 175, 220)       # skin
SHIRT = (150, 90, 70)        # operator torso


@dataclass
class SynthConfig:
    image_size: int = 128
    world_half: float = 0.25              # world x, y in [-half, half]
    camera_height: float = 0.8
    arm_base: tuple[float, float] = (0.0, -0.24)
    link1: float = 0.21
    link2: float = 0.21
    target_size: float = 0.030
    distractor_size: float = 0.028
    hand_radius: float = 0.030
    forearm_width: float = 0.042
    torso_width: float = 0.075
    link_width: float = 0.036
    gripper_length: float = 0.040
    gripper_width: float = 0.030
    chunk: int = 8
    action_scale: float = 0.05
    success_threshold: float = 0.030
    noise_sigma: float = 3.0
    seed: int = 0

    @property
    def pixels_per_metre(self) -> float:
        return self.image_size / (2.0 * self.world_half)

    def camera(self, width: int | None = None, height: int | None = None,
               name: str = "overhead") -> Camera:
        """Top-down camera; default size follows ``image_size``."""
        width = int(width or self.image_size)
        height = int(height or self.image_size)
        base = self.image_size
        f = base * self.camera_height / (2.0 * self.world_half)
        K = np.array([[f, 0.0, base / 2.0],
                      [0.0, f, base / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        R = np.array([[1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0],
                      [0.0, 0.0, -1.0]], dtype=np.float64)
        T = make_transform(R, (0.0, 0.0, self.camera_height))
        return Camera(K=K, width=base, height=base, T_world_camera=T, name=name).scaled(width, height)

    def arm(self) -> PlanarArm:
        return PlanarArm(base=self.arm_base, link1=self.link1, link2=self.link2)


@dataclass
class Scene:
    image: np.ndarray                 # BGR uint8, HxWx3
    qpos: np.ndarray                  # (2,) joint angles
    ee: np.ndarray                    # (2,) metres
    target: np.ndarray                # (2,) metres
    distractor: np.ndarray            # (2,) metres
    side: str                         # "left" | "right"
    operator_present: bool
    masks: dict[str, np.ndarray]      # boolean HxW masks
    action_chunk: np.ndarray          # (chunk, 2) metres per step
    background: np.ndarray | None = None  # table-only frame, for background-reference inpainting

    @property
    def image_rgb(self) -> np.ndarray:
        return self.image[:, :, ::-1].copy()


def _px_point(camera: Camera, xy: np.ndarray) -> tuple[int, int]:
    p = np.array([xy[0], xy[1], 0.0], dtype=np.float64)
    uv = camera.project(p.reshape(1, 3))[0]
    return int(round(uv[0])), int(round(uv[1]))


def _draw_polygon(canvas: np.ndarray, camera: Camera, corners_xy: np.ndarray,
                  colour, mask_canvas: np.ndarray | None = None) -> None:
    pts = np.array([_px_point(camera, c) for c in corners_xy], dtype=np.int32)
    cv2.fillPoly(canvas, [pts.reshape(-1, 1, 2)], colour, lineType=cv2.LINE_AA)
    if mask_canvas is not None:
        cv2.fillPoly(mask_canvas, [pts.reshape(-1, 1, 2)], 255, lineType=cv2.LINE_AA)


def _draw_line(canvas: np.ndarray, camera: Camera, a: np.ndarray, b: np.ndarray,
               width_m: float, colour, mask_canvas: np.ndarray | None = None,
               ppm: float | None = None) -> None:
    ppm = ppm or camera.width / 0.5
    thickness = max(1, int(round(width_m * ppm)))
    pa, pb = _px_point(camera, a), _px_point(camera, b)
    cv2.line(canvas, pa, pb, colour, thickness, lineType=cv2.LINE_AA)
    if mask_canvas is not None:
        cv2.line(mask_canvas, pa, pb, 255, thickness, lineType=cv2.LINE_AA)


def _draw_circle(canvas: np.ndarray, camera: Camera, center: np.ndarray,
                 radius_m: float, colour, mask_canvas: np.ndarray | None = None,
                 ppm: float | None = None) -> None:
    ppm = ppm or camera.width / 0.5
    radius = max(1, int(round(radius_m * ppm)))
    p = _px_point(camera, center)
    cv2.circle(canvas, p, radius, colour, -1, lineType=cv2.LINE_AA)
    if mask_canvas is not None:
        cv2.circle(mask_canvas, p, radius, 255, -1, lineType=cv2.LINE_AA)


def _background(cfg: SynthConfig, rng: np.random.Generator) -> np.ndarray:
    n = cfg.image_size
    y = np.linspace(0, 1, n, dtype=np.float32)[:, None, None]
    x = np.linspace(0, 1, n, dtype=np.float32)[None, :, None]
    base = np.array(TABLE, dtype=np.float32).reshape(1, 1, 3)
    dark = np.array(TABLE_DARK, dtype=np.float32).reshape(1, 1, 3)
    shade = 0.75 + 0.25 * (1.0 - 0.35 * y - 0.15 * x)
    img = base * shade + dark * (1.0 - shade) * 0.35
    # faint saw-cut lines so the background is not perfectly flat
    for frac in (0.22, 0.66):
        pos = int(frac * (n - 1))
        img[pos:pos + 1, :, :] *= 0.96
    noise = rng.normal(0.0, 2.0, size=img.shape)
    img = np.clip(img + noise, 0, 255)
    return img.astype(np.uint8)


def _oriented_box(center: np.ndarray, angle: float, length: float, width: float) -> np.ndarray:
    direction = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-np.sin(angle), np.cos(angle)])
    hl, hw = length / 2.0, width / 2.0
    return np.array([
        center - direction * hl - normal * hw,
        center + direction * hl - normal * hw,
        center + direction * hl + normal * hw,
        center - direction * hl + normal * hw,
    ])


def _sample_position(rng: np.random.Generator, x_range: tuple[float, float],
                     y_range: tuple[float, float]) -> np.ndarray:
    return np.array([rng.uniform(*x_range), rng.uniform(*y_range)], dtype=np.float64)


def _reachable(cfg: SynthConfig, p: np.ndarray) -> bool:
    base = np.asarray(cfg.arm_base)
    r = float(np.linalg.norm(p - base))
    return abs(cfg.link1 - cfg.link2) + 1e-3 < r < cfg.link1 + cfg.link2 - 1e-3


def make_action_chunk(cfg: SynthConfig, start: np.ndarray, target: np.ndarray) -> np.ndarray:
    delta = (target - start) / cfg.chunk
    max_step = cfg.action_scale
    norm = float(np.linalg.norm(delta))
    if norm > max_step:
        delta = delta / norm * max_step
    return np.tile(delta.reshape(1, 2), (cfg.chunk, 1))


def sample_episode(cfg: SynthConfig, rng: np.random.Generator | None = None,
                   operator_present: bool = True) -> Scene:
    """Sample one scene and its straight-line action chunk."""
    rng = rng or np.random.default_rng(cfg.seed)
    side = "left" if rng.random() < 0.5 else "right"
    if side == "left":
        target = _sample_position(rng, (-0.160, -0.040), (-0.100, 0.040))
        distractor = _sample_position(rng, (0.040, 0.160), (-0.100, 0.040))
    else:
        target = _sample_position(rng, (0.040, 0.160), (-0.100, 0.040))
        distractor = _sample_position(rng, (-0.160, -0.040), (-0.100, 0.040))

    # Start the gripper just above/below the target, far enough that the hand and
    # the forearm band do not cover the target.  The operator works at the object.
    for _ in range(400):
        dy = rng.choice([-1.0, 1.0]) * rng.uniform(0.070, 0.100)
        dx = rng.uniform(-0.030, 0.030)
        start = target + np.array([dx, dy])
        if (-0.19 <= start[0] <= 0.19 and -0.17 <= start[1] <= 0.11
                and _reachable(cfg, start)):
            break
    else:  # pragma: no cover - extremely unlikely
        start = target + np.array([0.0, 0.08])

    try:
        qpos = cfg.arm().inverse(start)
    except ValueError:  # pragma: no cover
        qpos = cfg.arm().inverse(np.array([0.0, -0.02]))

    action = make_action_chunk(cfg, start, target)
    scene = render_scene(cfg, qpos, target, distractor, side,
                         operator_present=operator_present, rng=rng)
    scene.action_chunk = action
    return scene


def render_scene(cfg: SynthConfig, qpos: Sequence[float], target: Sequence[float],
                 distractor: Sequence[float], side: str,
                 operator_present: bool = True,
                 rng: np.random.Generator | None = None) -> Scene:
    """Render one scene.  ``qpos`` is the arm state, ``side`` the operator side."""
    rng = rng or np.random.default_rng(cfg.seed)
    n = cfg.image_size
    camera = cfg.camera()
    arm = cfg.arm()
    fk = arm.forward(qpos)
    ee = fk["end_effector"][:2]
    angle = float(fk["angle"][0])
    target = np.asarray(target, dtype=np.float64).reshape(2)
    distractor = np.asarray(distractor, dtype=np.float64).reshape(2)
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")

    image = _background(cfg, rng)
    background = image.copy()
    masks = {k: np.zeros((n, n), dtype=np.uint8) for k in
             ("operator", "hand", "forearm", "torso", "target", "distractor", "robot")}

    # distractor first, target on top
    _draw_polygon(image, camera,
                  _oriented_box(distractor, 0.0, cfg.distractor_size, cfg.distractor_size),
                  DISTRACTOR, masks["distractor"])
    _draw_polygon(image, camera,
                  _oriented_box(target, 0.0, cfg.target_size, cfg.target_size),
                  TARGET, masks["target"])

    # robot arm
    base2 = fk["base"][:2]
    elbow2 = fk["elbow"][:2]
    _draw_line(image, camera, base2, elbow2, cfg.link_width, ROBOT, masks["robot"])
    _draw_line(image, camera, elbow2, ee, cfg.link_width, ROBOT, masks["robot"])
    gripper = _oriented_box(ee + 0.02 * np.array([np.cos(angle), np.sin(angle)]),
                            angle, cfg.gripper_length, cfg.gripper_width)
    _draw_polygon(image, camera, gripper, GRIPPER, masks["robot"])
    # jaw gap
    gap_a = ee + 0.02 * np.array([np.cos(angle), np.sin(angle)])
    gap_b = ee + 0.04 * np.array([np.cos(angle), np.sin(angle)])
    _draw_line(image, camera, gap_a, gap_b, 0.006, TABLE, masks["robot"])

    if operator_present:
        # torso at the side edge
        if side == "left":
            torso = np.array([[-0.25, -0.23], [-0.25 + cfg.torso_width, -0.23],
                              [-0.25 + cfg.torso_width, 0.20], [-0.25, 0.20]])
            edge_x = -0.25
        else:
            torso = np.array([[0.25 - cfg.torso_width, -0.23], [0.25, -0.23],
                              [0.25, 0.20], [0.25 - cfg.torso_width, 0.20]])
            edge_x = 0.25
        _draw_polygon(image, camera, torso, SHIRT, masks["torso"])
        masks["operator"] = np.maximum(masks["operator"], masks["torso"])

        # forearm from the end-effector to the side edge
        forearm_end = np.array([edge_x, ee[1] + 0.015])
        _draw_line(image, camera, ee, forearm_end, cfg.forearm_width, SKIN, masks["forearm"])
        masks["operator"] = np.maximum(masks["operator"], masks["forearm"])

        # hand at the end-effector
        _draw_circle(image, camera, ee, cfg.hand_radius, SKIN, masks["hand"])
        masks["operator"] = np.maximum(masks["operator"], masks["hand"])

    # photometric noise / blur
    image = np.clip(image.astype(np.float32)
                    + rng.normal(0.0, cfg.noise_sigma, size=image.shape), 0, 255).astype(np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), 0)

    bool_masks = {k: v > 0 for k, v in masks.items()}
    return Scene(image=image, qpos=np.asarray(qpos, dtype=np.float64),
                 ee=ee.astype(np.float64), target=target, distractor=distractor,
                 side=side, operator_present=operator_present,
                 masks=bool_masks, action_chunk=np.zeros((cfg.chunk, 2)),
                 background=background)

def sample_contact_pair(cfg: SynthConfig, seed: int) -> tuple[Scene, Scene]:
    """A paired operator / clean scene where the hand covers the target.

    Used only by the inpainting experiment: it isolates the case in which the
    operator occludes the object itself, so no reconstruction method can recover
    it.  The clean scene is rendered with the same background and noise seed.
    """
    from dataclasses import replace

    rng = np.random.default_rng(seed)
    base = sample_episode(cfg, rng, operator_present=True)
    # A slightly larger hand and a target placed beside the gripper: the target
    # is visible in the clean scene but fully under the hand in the operator
    # scene.  Without this separation the robot gripper itself hides the target
    # in the clean reference, which would make the inpainting metric meaningless.
    contact_cfg = replace(cfg, hand_radius=0.050, target_size=0.022,
                          gripper_width=0.024)
    fk = contact_cfg.arm().forward(base.qpos)
    arm_angle = float(fk["angle"][0])
    perpendicular = np.array([-np.sin(arm_angle), np.cos(arm_angle)])
    sign = -1.0 if rng.random() < 0.5 else 1.0
    target = base.ee + sign * 0.034 * perpendicular
    if base.side == "left":
        distractor = _sample_position(rng, (0.040, 0.160), (-0.100, 0.040))
    else:
        distractor = _sample_position(rng, (-0.160, -0.040), (-0.100, 0.040))
    scene_op = render_scene(contact_cfg, base.qpos, target, distractor, base.side,
                            operator_present=True,
                            rng=np.random.default_rng(seed + 1))
    scene_clean = render_scene(contact_cfg, base.qpos, target, distractor, base.side,
                               operator_present=False,
                               rng=np.random.default_rng(seed + 1))
    return scene_op, scene_clean
