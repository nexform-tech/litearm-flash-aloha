#!/usr/bin/env python3
"""Serve a LeRobot policy over a small TCP protocol for the Isaac Sim client.

The Isaac Sim Python does not carry the training stack.  This server runs in the
project environment, loads the checkpoint, applies the same FlashTransform mask
used for training, and returns an action chunk per request.  One client is
served at a time; each reset reseeds the flow-matching sampler.

Wire format: one type byte, then for infer a 4-byte big-endian payload length
and an ``np.savez`` payload with ``state``, ``front``, ``wrist`` and ``task``.
The response is a 4-byte length and an ``np.savez`` payload with ``actions``.
Types: 1 reset (8-byte signed seed), 2 infer, 3 close.
"""
from __future__ import annotations

import argparse
import io
import json
import socket
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
STATE = "observation.state"


def recv_exact(connection: socket.socket, count: int) -> bytes:
    chunks = []
    while count:
        chunk = connection.recv(count)
        if not chunk:
            raise ConnectionError("client closed the connection")
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def recv_message(connection: socket.socket):
    kind = recv_exact(connection, 1)[0]
    if kind == 3:
        return kind, None
    if kind == 1:
        return kind, struct.unpack(">q", recv_exact(connection, 8))[0]
    if kind == 2:
        (length,) = struct.unpack(">I", recv_exact(connection, 4))
        return kind, recv_exact(connection, length)
    raise ValueError(f"unknown message type {kind}")


def send_arrays(connection: socket.socket, **arrays) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    payload = buffer.getvalue()
    connection.sendall(struct.pack(">I", len(payload)) + payload)


def camera_role(key: str) -> str | None:
    name = key.lower()
    if "front" in name or name.endswith("camera1"):
        return "front"
    if "wrist" in name or name.endswith("camera2"):
        return "wrist"
    return None


def load_policy(checkpoint: Path, device: torch.device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    cfg.device = str(device)
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(checkpoint, config=cfg, local_files_only=True).to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return cfg, policy, pre, post


class Server:
    def __init__(self, args):
        self.device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg, self.policy, self.pre, self.post = load_policy(args.checkpoint.resolve(), self.device)
        if tuple(self.cfg.input_features[STATE].shape) != (8,):
            raise ValueError("the checkpoint must consume eight state values")
        self.image_keys = {role: key for key, feature in self.cfg.input_features.items()
                           if (role := camera_role(key)) is not None}
        if set(self.image_keys) != {"front", "wrist"}:
            raise ValueError(f"the checkpoint must consume front and wrist cameras: {self.image_keys}")
        self.transform = None
        if args.mask_config is not None:
            from occlusion_masking.lerobot_workflow import FlashTransform

            if args.image_size is None:
                raise ValueError("--image-size WIDTHxHEIGHT is required with a mask")
            width, height = args.image_size
            self.transform = FlashTransform(
                args.mask_config.resolve(), args.mask_strategy,
                {FRONT: (width, height), WRIST: (width, height)},
                [f"joint{i}.pos" for i in range(1, 8)] + ["gripper.pos"],
                args.mask_joint_unit,
            )

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.policy.reset()
        self.pre.reset()

    def infer(self, payload: bytes) -> np.ndarray:
        from lerobot.policies.utils import prepare_observation_for_inference

        with np.load(io.BytesIO(payload)) as data:
            state = np.asarray(data["state"], dtype=np.float32).reshape(8)
            front = np.asarray(data["front"], dtype=np.uint8)
            wrist = np.asarray(data["wrist"], dtype=np.uint8)
            task = str(data["task"].item())
        images = {FRONT: front, WRIST: wrist}
        if self.transform is not None:
            images = self.transform(images, state)
        observation = {STATE: state}
        observation[self.image_keys["front"]] = images[FRONT]
        observation[self.image_keys["wrist"]] = images[WRIST]
        with torch.inference_mode():
            batch = prepare_observation_for_inference(observation, self.device, task, "litearm_grip_camera")
            batch = self.pre(batch)
            actions = self.policy.predict_action_chunk(batch)
            actions = self.post(actions)
        return np.asarray(actions.detach().float().cpu().numpy(), dtype=np.float32).reshape(-1, 8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--mask-config", type=Path)
    parser.add_argument("--mask-strategy")
    parser.add_argument("--mask-joint-unit", choices=("rad", "deg"), default="rad")
    parser.add_argument("--image-size", help="WIDTHxHEIGHT for the mask calibration")
    args = parser.parse_args()
    if (args.mask_config is None) != (args.mask_strategy is None):
        parser.error("--mask-config and --mask-strategy must be provided together")
    if args.image_size:
        width, height = args.image_size.lower().split("x")
        args.image_size = (int(width), int(height))
    server = Server(args)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.host, args.port))
        listener.listen(1)
        print("READY " + json.dumps({"ready": True, "host": args.host, "port": args.port,
                          "policy": type(server.policy).__name__,
                          "image_keys": server.image_keys,
                          "mask": server.transform.contract() if server.transform else None}),
              flush=True)
        connection, _ = listener.accept()
        with connection:
            while True:
                kind, message = recv_message(connection)
                if kind == 3:
                    break
                if kind == 1:
                    server.reset(int(message))
                    send_arrays(connection, ok=np.array([1], dtype=np.uint8))
                else:
                    actions = server.infer(message)
                    send_arrays(connection, actions=actions)


if __name__ == "__main__":
    main()
