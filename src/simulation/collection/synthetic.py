"""Generate and hold the synthetic episode arrays used by the experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from ..synth import SynthConfig, sample_episode


@dataclass
class EpisodeSet:
    images: np.ndarray          # (N,H,W,3) BGR uint8
    backgrounds: np.ndarray     # (N,H,W,3) BGR uint8
    qpos: np.ndarray            # (N,2)
    ee: np.ndarray              # (N,2) metres
    target: np.ndarray          # (N,2) metres
    action: np.ndarray          # (N,chunk,2), normalised by action_scale
    operator_masks: np.ndarray  # (N,H,W) bool
    target_masks: np.ndarray    # (N,H,W) bool
    robot_masks: np.ndarray     # (N,H,W) bool
    sides: np.ndarray           # (N,) object array of str

    def __len__(self) -> int:
        return len(self.images)

    def subset(self, indices) -> "EpisodeSet":
        idx = np.asarray(indices, dtype=np.int64)
        return EpisodeSet(
            images=self.images[idx], backgrounds=self.backgrounds[idx],
            qpos=self.qpos[idx], ee=self.ee[idx], target=self.target[idx],
            action=self.action[idx], operator_masks=self.operator_masks[idx],
            target_masks=self.target_masks[idx], robot_masks=self.robot_masks[idx],
            sides=self.sides[idx],
        )


def generate_episodes(cfg: SynthConfig, n: int, seed: int,
                      operator_present: bool = True,
                      progress: bool = False) -> EpisodeSet:
    """Generate ``n`` episodes.  Same seed + flag-on/off gives paired scenes."""
    images, backgrounds, qpos, ee, target, actions = [], [], [], [], [], []
    op_masks, tgt_masks, robot_masks, sides = [], [], [], []
    for i in range(n):
        scene = sample_episode(cfg, np.random.default_rng(seed + i),
                               operator_present=operator_present)
        images.append(scene.image)
        backgrounds.append(scene.background if scene.background is not None else scene.image)
        qpos.append(scene.qpos)
        ee.append(scene.ee)
        target.append(scene.target)
        actions.append(scene.action_chunk / cfg.action_scale)
        op_masks.append(scene.masks["operator"] if operator_present
                        else np.zeros(scene.image.shape[:2], dtype=bool))
        tgt_masks.append(scene.masks["target"])
        robot_masks.append(scene.masks["robot"])
        sides.append(scene.side)
        if progress and (i + 1) % 500 == 0:
            print(f"  generated {i + 1}/{n}", flush=True)
    return EpisodeSet(
        images=np.stack(images), backgrounds=np.stack(backgrounds),
        qpos=np.stack(qpos), ee=np.stack(ee), target=np.stack(target),
        action=np.stack(actions), operator_masks=np.stack(op_masks),
        target_masks=np.stack(tgt_masks), robot_masks=np.stack(robot_masks),
        sides=np.asarray(sides),
    )
