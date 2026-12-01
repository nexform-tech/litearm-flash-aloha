"""Load local LeRobot policies and predict absolute action chunks."""

from pathlib import Path


def load_policy(checkpoint: Path, device: str | None, n_action_steps: int | None = None):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    chosen = torch.device(device or cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg.device = str(chosen)
    if n_action_steps is not None:
        if not 1 <= n_action_steps <= cfg.chunk_size:
            raise ValueError(f"n_action_steps must be within 1..{cfg.chunk_size}")
        cfg.n_action_steps = n_action_steps
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(checkpoint, config=cfg, local_files_only=True).to(chosen).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": str(chosen)}},
    )
    return cfg, policy, pre, post, chosen


def predict_action_chunk(bundle, observations: dict, task: str, channels: int):
    import torch
    from lerobot.policies.utils import prepare_observation_for_inference

    _, policy, pre, post, device = bundle
    with torch.inference_mode():
        batch = prepare_observation_for_inference(observations, device, task, "litearm_grip_camera")
        result = post(policy.predict_action_chunk(pre(batch))).detach().float().cpu().numpy()
    if result.ndim != 3 or result.shape[0] != 1 or not result.shape[1] or result.shape[2] != channels:
        raise ValueError(f"expected one action chunk with shape [1, steps, {channels}], got {result.shape}")
    return result[0]
