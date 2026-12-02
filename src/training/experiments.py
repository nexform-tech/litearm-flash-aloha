"""Train and compare mask conditions on the synthetic planar diagnostic."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from masking import FixedRegion, MaskAugment, Masker, ProjectPolygon
from masking.geometry import Camera
from masking.inpainting import background_reference_inpaint
from simulation.collection.synthetic import EpisodeSet
from simulation.synth import SynthConfig

from .policy import (
    ChunkPolicy, direction_accuracy, saliency_operator_fraction, side_accuracy, success_from_chunks,
)


HAND_CORNERS = np.array([[-0.040, -0.040, 0.0], [0.040, -0.040, 0.0],
                         [0.040, 0.040, 0.0], [-0.040, 0.040, 0.0]])
BAND_CORNERS = np.array([[-0.350, -0.035, 0.0], [0.350, -0.035, 0.0],
                         [0.350, 0.050, 0.0], [-0.350, 0.050, 0.0]])
SIDE_LEFT = FixedRegion("overhead", (0.0, 0.16), (0.0, 1.0))
SIDE_RIGHT = FixedRegion("overhead", (0.84, 1.0), (0.0, 1.0))


def mask_ops(kind: str) -> list:
    hand = ProjectPolygon("overhead", HAND_CORNERS, "end_effector")
    band = ProjectPolygon("overhead", BAND_CORNERS, "end_effector")
    if kind == "fk":
        return [hand]
    if kind == "hand_band":
        return [hand, band]
    if kind == "static":
        return [SIDE_LEFT, SIDE_RIGHT]
    if kind == "full":
        return [hand, band, SIDE_LEFT, SIDE_RIGHT]
    raise ValueError(f"unknown mask kind {kind!r}")


def build_masker(cfg: SynthConfig, kind: str, dilate_px: int = 0,
                 jitter_px: float = 0.0, probability: float = 1.0,
                 camera: Camera | None = None) -> Masker:
    augment = MaskAugment(dilate_px=dilate_px, jitter_px=jitter_px,
                          probability=probability)
    return Masker(mask_ops(kind), {"overhead": camera or cfg.camera()},
                  cfg.arm(), augment=augment, strategy_name=kind)


@dataclass
class OcclusionTransform:
    """Apply one synthetic baseline to a recorded planar sample."""

    mode: str
    masker: Masker | None = None

    def __call__(self, image: np.ndarray, qpos: np.ndarray, operator_mask: np.ndarray,
                 background: np.ndarray, rng: np.random.Generator, train: bool) -> np.ndarray:
        if self.masker is not None:
            masked, _ = self.masker.apply({"overhead": image}, qpos, augment=True, rng=rng)
            return masked["overhead"]
        if self.mode == "inpaint_bg" and train:
            return background_reference_inpaint(image, operator_mask, background)
        return image


def transform_for(name: str, cfg: SynthConfig) -> OcclusionTransform:
    kinds = {"mask_hand_band": "hand_band", "mask_full": "full"}
    if name in kinds:
        return OcclusionTransform(name, build_masker(cfg, kinds[name], dilate_px=1))
    if name in ("raw", "inpaint_bg"):
        return OcclusionTransform(name)
    raise ValueError(f"unknown condition {name!r}")


class SceneDataset(Dataset):
    def __init__(self, data: EpisodeSet, transform: OcclusionTransform,
                 cfg: SynthConfig, train: bool, seed: int = 0):
        self.data = data
        self.transform = transform
        self.cfg = cfg
        self.train = train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int):
        rng = np.random.default_rng(self.seed + i + (0 if self.train else 10_000_000))
        image = self.transform(self.data.images[i], self.data.qpos[i],
                               self.data.operator_masks[i], self.data.backgrounds[i],
                               rng, self.train)
        img = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1])).float() / 255.0
        img = img.permute(2, 0, 1).contiguous()
        proprio = torch.from_numpy(
            (self.data.ee[i] / self.cfg.world_half).astype(np.float32))
        action = torch.from_numpy(self.data.action[i].astype(np.float32))
        return img, proprio, action


def train_condition(name: str, cfg: SynthConfig, train_set: EpisodeSet,
                    val_set: EpisodeSet, device: torch.device,
                    epochs: int = 12, batch_size: int = 64, lr: float = 1e-3,
                    seed: int = 0) -> tuple[ChunkPolicy, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    transform = transform_for(name, cfg)
    model = ChunkPolicy(cfg.image_size, 2, cfg.chunk, width=32).to(device)
    train_ds = SceneDataset(train_set, transform, cfg, train=True, seed=seed)
    val_ds = SceneDataset(val_set, transform, cfg, train=False, seed=seed)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.MSELoss()
    history = {"train_loss": [], "val_loss": []}

    def run_epoch(train: bool) -> float:
        model.train(train)
        loader = train_dl if train else val_dl
        total, count = 0.0, 0
        for img, prop, act in loader:
            img, prop, act = img.to(device), prop.to(device), act.to(device)
            if train:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                pred = model(img, prop)
                loss = loss_fn(pred, act) + 0.5 * loss_fn(
                    pred.sum(dim=1), act.sum(dim=1))
            if train:
                loss.backward()
                opt.step()
            total += float(loss.item()) * len(img)
            count += len(img)
        return total / max(1, count)

    start = time.time()
    for epoch in range(epochs):
        tr = run_epoch(True)
        va = run_epoch(False)
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        print(f"  [{name}] epoch {epoch + 1}/{epochs} train {tr:.5f} val {va:.5f}",
              flush=True)
        sched.step()
    history["seconds"] = time.time() - start
    return model, history


def _collect_transformed(data: EpisodeSet, transform: OcclusionTransform,
                         cfg: SynthConfig, seed: int = 0) -> np.ndarray:
    images = []
    for i in range(len(data)):
        rng = np.random.default_rng(seed + i + 10_000_000)
        images.append(transform(data.images[i], data.qpos[i], data.operator_masks[i],
                                data.backgrounds[i], rng, False))
    return np.stack(images)


@torch.no_grad()
def evaluate_condition(model: ChunkPolicy, data: EpisodeSet,
                       transform: OcclusionTransform, cfg: SynthConfig,
                       device: torch.device) -> dict:
    model.eval()
    ds = SceneDataset(data, transform, cfg, train=False, seed=0)
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    preds = []
    for img, prop, _ in dl:
        preds.append(model(img.to(device), prop.to(device)).cpu().numpy())
    pred = np.concatenate(preds, axis=0) if preds else np.zeros((0, cfg.chunk, 2))
    chunks_m = pred * cfg.action_scale
    success = success_from_chunks(data.ee, chunks_m, data.target, cfg.success_threshold)
    final = data.ee + chunks_m.sum(axis=1)
    dist = np.linalg.norm(final - data.target, axis=1)
    mse_norm = float(np.mean((pred - data.action) ** 2))
    return {
        "success": float(success.mean()),
        "side_accuracy": side_accuracy(data.ee, chunks_m, data.target),
        "direction_accuracy": direction_accuracy(data.ee, chunks_m, data.target),
        "mse_norm": mse_norm,
        "final_distance_mean": float(dist.mean()),
        "n": int(len(data)),
    }


def evaluate_with_saliency(model: ChunkPolicy, data: EpisodeSet,
                           transform: OcclusionTransform, cfg: SynthConfig,
                           device: torch.device) -> dict:
    metrics = evaluate_condition(model, data, transform, cfg, device)
    images = _collect_transformed(data, transform, cfg)
    proprio = (data.ee / cfg.world_half).astype(np.float32)
    metrics["saliency_operator"] = saliency_operator_fraction(
        model, images, proprio, data.operator_masks, device=device)
    return metrics
