import torch
import pytest
from src.multiscale_denoiser import MultiScaleDenoiser, count_parameters
from src.blocks import SinusoidalTimeEmbedding, Downsample
from src.receptive_field import receptive_field
from src.process import make_beta_schedule, q_sample
from src.schedule import LinearNoiseSchedule
from src.objective import epsilon_prediction_loss


def test_output_shape_matches_rgb_input():
    model = MultiScaleDenoiser(base_channels=8)
    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([0, 999])
    assert model(x, t).shape == x.shape


def test_odd_spatial_dimensions_are_recovered_exactly():
    model = MultiScaleDenoiser(base_channels=8)
    x = torch.randn(1, 3, 31, 29)
    t = torch.tensor([123])
    assert model(x, t).shape == x.shape


def test_time_embedding_shape_and_timestep_dependence():
    embedding = SinusoidalTimeEmbedding(63)
    t = torch.tensor([2, 50, 900])
    out = embedding(t)
    assert out.shape == (3, 63)
    assert not torch.allclose(out[0], out[1])


def test_downsample_uses_ceil_for_odd_sizes():
    module = Downsample(8, 16)
    y = module(torch.randn(2, 8, 31, 29))
    assert y.shape == (2, 16, 16, 15)


def test_receptive_field_known_case():
    report = receptive_field([(3, 1, 1), (3, 2, 1), (3, 1, 1)])
    assert report[-1] == {"layer": 3, "receptive_field": 9, "jump": 2}


def test_receptive_field_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        receptive_field([(3, 0, 1)])


def test_forward_backward_and_optimizer_step():
    torch.manual_seed(7)
    model = MultiScaleDenoiser(base_channels=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x0 = torch.randn(2, 3, 16, 16)
    t = torch.tensor([10, 500])
    schedule = LinearNoiseSchedule(num_timesteps=1000)
    loss, _ = epsilon_prediction_loss(model, x0, schedule, timesteps=t)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()


def test_q_sample_uses_supplied_noise_deterministically():
    x0 = torch.zeros(2, 3, 8, 8)
    noise = torch.ones_like(x0)
    t = torch.tensor([0, 5])
    betas = make_beta_schedule(10)
    xt1, eps1 = q_sample(x0, t, betas, noise)
    xt2, eps2 = q_sample(x0, t, betas, noise)
    assert torch.equal(xt1, xt2)
    assert torch.equal(eps1, eps2)
    assert torch.allclose(eps1, noise)


def test_invalid_timestep_is_rejected():
    x0 = torch.zeros(1, 3, 8, 8)
    betas = make_beta_schedule(10)
    with pytest.raises(ValueError):
        q_sample(x0, torch.tensor([10]), betas)


def test_parameter_count_is_positive():
    model = MultiScaleDenoiser(base_channels=8)
    assert count_parameters(model) > 0
    assert count_parameters(model, trainable_only=False) >= count_parameters(model)
