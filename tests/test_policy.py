import numpy as np
import torch

from occlusion_masking.policy import (
    ChunkPolicy, direction_accuracy, success_from_chunks,
)


def test_forward_shape_and_finite():
    model = ChunkPolicy(image_size=128, chunk=8, width=16)
    image = torch.rand(4, 3, 128, 128)
    proprio = torch.rand(4, 2)
    out = model(image, proprio)
    assert out.shape == (4, 8, 2)
    assert torch.isfinite(out).all()


def test_success_and_direction_metrics():
    start = np.array([[0.0, 0.0], [0.0, 0.0]])
    target = np.array([[0.1, 0.0], [-0.1, 0.0]])
    chunks = np.zeros((2, 8, 2))
    chunks[0, :, 0] = 0.1 / 8
    chunks[1, :, 0] = -0.1 / 8
    success = success_from_chunks(start, chunks, target, 0.01)
    assert success.tolist() == [True, True]
    assert direction_accuracy(start, chunks, target) == 1.0


def test_training_step_reduces_loss_on_a_fixed_batch():
    torch.manual_seed(0)
    model = ChunkPolicy(image_size=64, chunk=4, width=16)
    image = torch.rand(8, 3, 64, 64)
    proprio = torch.rand(8, 2)
    action = torch.zeros(8, 4, 2)
    action[:, :, 0] = 0.2
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.MSELoss()
    initial = None
    for step in range(30):
        opt.zero_grad()
        pred = model(image, proprio)
        loss = loss_fn(pred, action)
        loss.backward()
        opt.step()
        if initial is None:
            initial = float(loss)
    assert float(loss) < initial
