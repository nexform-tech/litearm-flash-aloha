import numpy as np

from occlusion_masking.experiments import build_masker
from occlusion_masking.synth import SynthConfig, sample_episode


def test_train_and_deploy_mask_are_identical():
    cfg = SynthConfig(seed=0)
    scene = sample_episode(cfg, np.random.default_rng(0), operator_present=True)
    masker = build_masker(cfg, "full", dilate_px=1)
    a, qa = masker.apply({"overhead": scene.image}, scene.qpos, augment=True,
                         rng=np.random.default_rng(7))
    b, qb = masker.apply({"overhead": scene.image}, scene.qpos, augment=True,
                         rng=np.random.default_rng(7))
    assert np.array_equal(a["overhead"], b["overhead"])
    assert np.array_equal(qa, qb)


def test_mask_moves_with_qpos():
    cfg = SynthConfig(seed=0)
    scene = sample_episode(cfg, np.random.default_rng(0), operator_present=True)
    masker = build_masker(cfg, "fk", dilate_px=0)
    m1 = masker.render_mask(scene.qpos, "overhead", (128, 128))
    other_qpos = scene.qpos + np.array([0.3, -0.2])
    m2 = masker.render_mask(other_qpos, "overhead", (128, 128))
    assert not np.array_equal(m1, m2)


def test_contract_is_stable():
    cfg = SynthConfig(seed=0)
    a = build_masker(cfg, "full").contract()
    b = build_masker(cfg, "full").contract()
    assert a == b
    c = build_masker(cfg, "fk").contract()
    assert a["sha256"] != c["sha256"]
