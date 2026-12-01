"""A small action-chunking policy used by the synthetic diagnostic.

It is deliberately tiny (a few hundred thousand parameters): the point is to
measure whether the policy leans on the operator pixels, not to set a benchmark.
The architecture is a three-layer CNN over the image, an MLP over proprioception,
and an 8-step action head (the same action-chunking shape as ACT).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn


class ChunkPolicy(nn.Module):
    def __init__(self, image_size: int = 128, proprio_dim: int = 2,
                 chunk: int = 8, width: int = 32):
        super().__init__()
        self.image_size = image_size
        self.chunk = chunk
        self.proprio_dim = proprio_dim

        def block(cin: int, cout: int, stride: int = 2) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.GroupNorm(min(8, cout), cout),
                nn.ReLU(inplace=True),
            )

        self.encoder = nn.Sequential(
            block(3, width, 2),
            block(width, width * 2, 2),
            block(width * 2, width * 4, 2),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.proprio = nn.Sequential(
            nn.Linear(proprio_dim, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 32), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 4 * 8 * 8 + 32, 128), nn.ReLU(inplace=True),
            nn.Linear(128, chunk * 2),
        )

    def forward(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """image: (B,3,H,W) float [0,1]; proprio: (B,P); returns (B,chunk,2)."""
        feat = self.encoder(image).flatten(1)
        prop = self.proprio(proprio)
        out = self.head(torch.cat([feat, prop], dim=1))
        return out.reshape(-1, self.chunk, 2)


@dataclass
class PolicyBatch:
    images: np.ndarray        # (N,H,W,3) uint8 BGR
    proprio: np.ndarray       # (N,2) metres
    actions: np.ndarray       # (N,chunk,2) metres
    operator_masks: np.ndarray | None = None  # (N,H,W) bool
    target_masks: np.ndarray | None = None    # (N,H,W) bool
    ee: np.ndarray | None = None
    target: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.images)


def to_tensor(image: np.ndarray, proprio: np.ndarray, device: torch.device):
    """BGR uint8 (N,H,W,3) -> float RGB CHW (N,3,H,W), plus proprio tensor."""
    img = torch.from_numpy(np.ascontiguousarray(image[:, :, :, ::-1])).float() / 255.0
    img = img.permute(0, 3, 1, 2).contiguous().to(device)
    prop = torch.from_numpy(np.asarray(proprio, dtype=np.float32)).to(device)
    return img, prop


def predict_chunks(model: nn.Module, images: np.ndarray, proprio: np.ndarray,
                   batch_size: int = 128, device: torch.device | str = "cpu") -> np.ndarray:
    model.eval()
    device = torch.device(device)
    out = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            img, prop = to_tensor(images[start:start + batch_size],
                                  proprio[start:start + batch_size], device)
            out.append(model(img, prop).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, model.chunk, 2))


def success_from_chunks(start: np.ndarray, chunks: np.ndarray,
                        target: np.ndarray, threshold: float) -> np.ndarray:
    """Final open-loop position within ``threshold`` of the target."""
    final = start + chunks.sum(axis=1)
    return np.linalg.norm(final - target, axis=1) <= threshold


def side_accuracy(start: np.ndarray, chunks: np.ndarray, target: np.ndarray) -> float:
    """Whether the first action's x sign matches the target's side."""
    dx_pred = chunks[:, 0, 0]
    dx_true = target[:, 0] - start[:, 0]
    valid = np.abs(dx_true) > 1e-4
    if not valid.any():
        return 1.0
    return float(np.mean(np.sign(dx_pred[valid]) == np.sign(dx_true[valid])))


def direction_accuracy(start: np.ndarray, chunks: np.ndarray, target: np.ndarray) -> float:
    """Fraction of samples whose total predicted displacement points at the target."""
    true = target - start
    pred = chunks.sum(axis=1)
    dot = (pred * true).sum(axis=1)
    return float(np.mean(dot > 0))


def saliency_operator_fraction(model: nn.Module, images: np.ndarray,
                               proprio: np.ndarray, operator_masks: np.ndarray,
                               device: torch.device | str = "cpu",
                               batch_size: int = 64) -> float:
    """Fraction of input-gradient mass that falls on the operator region.

    A crude but useful shortcut probe: if the policy reads the demonstrator, the
    gradient of its action w.r.t. the pixels concentrates inside the operator
    mask.  Computed on operator-present frames only.
    """
    device = torch.device(device)
    model.eval()
    total_inside, total_all = 0.0, 0.0
    for start in range(0, len(images), batch_size):
        img, prop = to_tensor(images[start:start + batch_size],
                              proprio[start:start + batch_size], device)
        img.requires_grad_(True)
        action = model(img, prop)
        # scalar summary of the predicted chunk
        score = action.sum(dim=(1, 2)).sum()
        grad = torch.autograd.grad(score, img, retain_graph=False)[0]
        sal = grad.abs().sum(dim=1)  # (B,H,W)
        masks = torch.from_numpy(operator_masks[start:start + batch_size]).to(device)
        total_inside += float((sal * masks).sum().item())
        total_all += float(sal.sum().item())
    return total_inside / total_all if total_all > 0 else 0.0
