import numpy as np

from occlusion_masking.experiments import (
    BAND_CORNERS, HAND_CORNERS, SIDE_LEFT, SIDE_RIGHT, build_masker,
)
from occlusion_masking.geometry import Camera
from occlusion_masking.masking import (
    BlankCamera, FixedRegion, MaskAugment, Masker, ProjectPolygon, ZeroProprioception,
)
from occlusion_masking.synth import SynthConfig, sample_episode


def make_scene(seed=0):
    cfg = SynthConfig(seed=seed)
    scene = sample_episode(cfg, np.random.default_rng(seed), operator_present=True)
    return cfg, scene


def test_hand_mask_covers_hand_and_spares_target():
    cfg, scene = make_scene()
    masker = build_masker(cfg, "fk", dilate_px=1)
    mask = masker.render_mask(scene.qpos, "overhead", (cfg.image_size, cfg.image_size),
                              augment=True) > 0
    assert mask[scene.masks["hand"]].mean() > 0.98
    assert mask[scene.masks["target"]].mean() == 0.0


def test_full_mask_covers_more_operator_than_fk():
    cfg, scene = make_scene()
    fk = build_masker(cfg, "fk", dilate_px=1).render_mask(
        scene.qpos, "overhead", (cfg.image_size, cfg.image_size), augment=True) > 0
    full = build_masker(cfg, "full", dilate_px=1).render_mask(
        scene.qpos, "overhead", (cfg.image_size, cfg.image_size), augment=True) > 0
    assert full[scene.masks["operator"]].mean() > fk[scene.masks["operator"]].mean()
    assert full[scene.masks["forearm"]].mean() > 0.95
    assert full[scene.masks["torso"]].mean() > 0.95


def test_static_region_covers_torso_not_hand():
    cfg, scene = make_scene()
    masker = build_masker(cfg, "static", dilate_px=1)
    mask = masker.render_mask(scene.qpos, "overhead", (cfg.image_size, cfg.image_size),
                              augment=True) > 0
    assert mask[scene.masks["torso"]].mean() > 0.95
    assert mask[scene.masks["hand"]].mean() < 0.5


def test_mask_is_resolution_independent():
    cfg, scene = make_scene()
    masker = build_masker(cfg, "full", dilate_px=0)
    a = masker.render_mask(scene.qpos, "overhead", (128, 128)) > 0
    b = masker.render_mask(scene.qpos, "overhead", (256, 256)) > 0
    assert abs(a.mean() - b.mean()) < 0.02


def test_augmentation_only_dilates():
    cfg, scene = make_scene()
    masker = build_masker(cfg, "full", dilate_px=3, jitter_px=0.0, probability=1.0)
    plain = masker.render_mask(scene.qpos, "overhead", (128, 128), augment=False) > 0
    aug = masker.render_mask(scene.qpos, "overhead", (128, 128), augment=True,
                             rng=np.random.default_rng(1)) > 0
    assert aug.sum() >= plain.sum()
    # every pixel that was masked without augmentation is still masked
    assert np.all(aug[plain])


def test_apply_does_not_mutate_input_and_zeroes_masked_pixels():
    cfg, scene = make_scene()
    masker = build_masker(cfg, "full", dilate_px=1)
    original = scene.image.copy()
    out, qpos = masker.apply({"overhead": scene.image}, scene.qpos, augment=True)
    assert np.array_equal(scene.image, original)
    mask = masker.render_mask(scene.qpos, "overhead", (128, 128), augment=True) > 0
    assert np.all(out["overhead"][mask] == 0)
    assert np.array_equal(qpos, scene.qpos)


def test_blank_and_zero_proprioception():
    cfg, scene = make_scene()
    masker = Masker([BlankCamera("overhead"), ZeroProprioception()],
                    {"overhead": cfg.camera()}, cfg.arm())
    out, qpos = masker.apply({"overhead": scene.image}, scene.qpos)
    assert out["overhead"].sum() == 0
    assert np.all(qpos == 0)


def test_contract_changes_with_calibration():
    cfg, scene = make_scene()
    ops = [ProjectPolygon("overhead", HAND_CORNERS)]
    a = Masker(ops, {"overhead": cfg.camera()}, cfg.arm()).contract()
    cam = cfg.camera()
    shifted = Camera(K=cam.K, width=cam.width, height=cam.height,
                     T_world_camera=cam.T_world_camera.copy())
    shifted.T_world_camera[0, 3] += 0.01
    b = Masker(ops, {"overhead": shifted}, cfg.arm()).contract()
    assert a["sha256"] != b["sha256"]
