import pytest
import torch

from src.imagegen.models import DiffusionUNet
from src.imagegen.models.blocks import SelfAttention2d
from src.imagegen.models.embeddings import SinusoidalTimeEmbedding
from src.imagegen.models.unet import count_parameters
from src.imagegen.diffusion import DDPMSchedule
from src.imagegen.training import ddpm_epsilon_loss


def tiny_model():
    return DiffusionUNet(
        in_channels=3, base_channels=8, channel_mults=(1, 2, 4),
        num_res_blocks=1, attention_levels=(1, 2), num_heads=4,
        dropout=0.0,
    )


def test_output_shape_matches_input():
    model = tiny_model()
    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([1, 900])
    assert model(x, t).shape == x.shape


def test_non_square_shape_with_valid_divisibility():
    model = tiny_model()
    x = torch.randn(1, 3, 32, 24)
    t = torch.tensor([300])
    assert model(x, t).shape == x.shape


def test_parameters_are_counted():
    model = tiny_model()
    assert count_parameters(model) > 0
    assert count_parameters(model, trainable_only=False) >= count_parameters(model)


def test_time_embedding_shape_and_odd_dimensions():
    embedding = SinusoidalTimeEmbedding(15)
    result = embedding(torch.tensor([0, 1, 999]))
    assert result.shape == (3, 15)
    assert torch.isfinite(result).all()


def test_attention_preserves_shape():
    attention = SelfAttention2d(channels=16, num_heads=4)
    x = torch.randn(2, 16, 8, 8)
    assert attention(x).shape == x.shape


def test_attention_rejects_invalid_head_divisibility():
    with pytest.raises(ValueError):
        SelfAttention2d(channels=10, num_heads=4)


def test_different_timesteps_can_change_prediction():
    torch.manual_seed(10)
    model = tiny_model().eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        y1 = model(x, torch.tensor([10]))
        y2 = model(x, torch.tensor([700]))
    assert not torch.allclose(y1, y2)


def test_invalid_timestep_batch_shape_raises():
    model = tiny_model()
    x = torch.randn(2, 3, 32, 32)
    with pytest.raises(ValueError):
        model(x, torch.tensor([10]))


def test_skip_path_and_backward_are_finite():
    model = tiny_model()
    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([100, 800])
    output = model(x, t)
    loss = output.square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_schedule_q_sample_matches_closed_form():
    schedule = DDPMSchedule(timesteps=10)
    x0 = torch.ones(2, 3, 4, 4)
    noise = torch.zeros_like(x0)
    t = torch.tensor([0, 9])
    noisy, used_noise = schedule.q_sample(x0, t, noise)
    expected = schedule.alpha_bars[t].view(2, 1, 1, 1).sqrt() * x0
    assert torch.allclose(noisy, expected)
    assert torch.equal(used_noise, noise)


def test_epsilon_objective_updates_model():
    model = tiny_model()
    schedule = DDPMSchedule(timesteps=20)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x0 = torch.randn(2, 3, 32, 32)
    optimizer.zero_grad(set_to_none=True)
    loss = ddpm_epsilon_loss(model, x0, schedule, torch.tensor([3, 14]))
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert loss.item() > 0
