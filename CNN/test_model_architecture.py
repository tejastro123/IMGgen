from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imagegen.models import (
    SinusoidalTimeEmbedding,
    TimeConditionedResidualBlock,
    TimeConditionedDenoiser,
)
from imagegen.diffusion import LinearNoiseSchedule
from imagegen.training import epsilon_prediction_loss


def test_sinusoidal_embedding_shape_and_finiteness():
    emb = SinusoidalTimeEmbedding(embedding_dim=127)
    result = emb(torch.tensor([0, 1, 17, 999]))
    assert result.shape == (4, 127)
    assert torch.isfinite(result).all()


def test_embedding_is_deterministic_and_timestep_sensitive():
    emb = SinusoidalTimeEmbedding(embedding_dim=64)
    t = torch.tensor([10, 10, 11])
    result = emb(t)
    assert torch.equal(result[0], result[1])
    assert not torch.allclose(result[0], result[2])


def test_residual_block_preserves_shape_and_has_gradients():
    block = TimeConditionedResidualBlock(32, 32, time_dim=128)
    x = torch.randn(2, 32, 16, 16, requires_grad=True)
    temb = torch.randn(2, 128)
    y = block(x, temb)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_denoiser_output_matches_input_shape():
    model = TimeConditionedDenoiser(base_channels=32, num_res_blocks=2)
    x = torch.randn(3, 3, 32, 32)
    t = torch.tensor([0, 150, 999])
    assert model(x, t).shape == x.shape


def test_denoiser_depends_on_timestep():
    torch.manual_seed(7)
    model = TimeConditionedDenoiser(base_channels=32, num_res_blocks=2).eval()
    x = torch.randn(1, 3, 32, 32)
    out_a = model(x, torch.tensor([10]))
    out_b = model(x, torch.tensor([900]))
    assert not torch.allclose(out_a, out_b)


def test_invalid_timestep_is_rejected():
    model = TimeConditionedDenoiser(base_channels=32, num_res_blocks=1)
    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 32, 32), torch.tensor([1000]))


def test_epsilon_objective_has_finite_gradients():
    torch.manual_seed(9)
    model = TimeConditionedDenoiser(base_channels=32, num_res_blocks=2)
    schedule = LinearNoiseSchedule(num_timesteps=1000)
    x0 = torch.rand(2, 3, 32, 32) * 2 - 1
    loss, details = epsilon_prediction_loss(model, x0, schedule)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert details["predicted_noise"].shape == x0.shape
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_schedule_rejects_shape_mismatch():
    schedule = LinearNoiseSchedule()
    with pytest.raises(ValueError):
        schedule.add_noise(torch.randn(2, 3, 8, 8), torch.randn(2, 1, 8, 8), torch.tensor([1, 2]))
