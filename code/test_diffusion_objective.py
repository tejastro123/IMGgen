import torch
from torch import nn

from diffusion_objective import (
    DiffusionSchedule,
    epsilon_prediction_loss,
    epsilon_vlb_weights,
    model_mean_from_epsilon,
    predict_epsilon_from_x0,
    predict_x0_from_epsilon,
    q_posterior,
    q_sample,
    weighted_epsilon_kl_term,
)


def make_schedule():
    return DiffusionSchedule.linear(num_timesteps=32, beta_start=1e-4, beta_end=0.02)


def test_q_sample_shape_and_exact_noise_return():
    schedule = make_schedule()
    x0 = torch.randn(4, 3, 8, 8)
    t = torch.tensor([0, 3, 10, 31], dtype=torch.long)
    noise = torch.randn_like(x0)
    xt, returned_noise = q_sample(x0, t, schedule, noise=noise)
    assert xt.shape == x0.shape
    assert torch.equal(returned_noise, noise)


def test_x0_reconstruction_from_exact_epsilon():
    schedule = make_schedule()
    x0 = torch.randn(3, 3, 8, 8)
    t = torch.tensor([0, 7, 31], dtype=torch.long)
    noise = torch.randn_like(x0)
    xt, _ = q_sample(x0, t, schedule, noise=noise)
    reconstructed = predict_x0_from_epsilon(xt, t, noise, schedule)
    assert torch.allclose(reconstructed, x0, atol=2e-5, rtol=2e-5)


def test_epsilon_reconstruction_from_x0():
    schedule = make_schedule()
    x0 = torch.randn(2, 3, 8, 8)
    t = torch.tensor([2, 20], dtype=torch.long)
    noise = torch.randn_like(x0)
    xt, _ = q_sample(x0, t, schedule, noise=noise)
    recovered = predict_epsilon_from_x0(xt, t, x0, schedule)
    assert torch.allclose(recovered, noise, atol=2e-5, rtol=2e-5)


def test_posterior_first_reverse_boundary_is_exact_clean_image():
    schedule = make_schedule()
    x0 = torch.randn(2, 3, 8, 8)
    xt = torch.randn_like(x0)
    t = torch.tensor([0, 0], dtype=torch.long)
    mean, variance = q_posterior(x0, xt, t, schedule)
    assert torch.equal(mean, x0)
    assert torch.equal(variance, torch.zeros_like(variance))


def test_epsilon_parameterized_reverse_mean_matches_true_posterior_mean():
    schedule = make_schedule()
    x0 = torch.randn(3, 3, 8, 8)
    t = torch.tensor([2, 8, 25], dtype=torch.long)
    noise = torch.randn_like(x0)
    xt, _ = q_sample(x0, t, schedule, noise=noise)
    true_mean, _ = q_posterior(x0, xt, t, schedule)
    predicted_mean = model_mean_from_epsilon(xt, t, noise, schedule)
    assert torch.allclose(predicted_mean, true_mean, atol=3e-5, rtol=3e-5)


def test_vlb_weights_exclude_decoder_term_and_are_finite():
    schedule = make_schedule()
    weights = epsilon_vlb_weights(schedule, variance_type="posterior")
    assert weights[0].item() == 0.0
    assert torch.isfinite(weights).all()
    assert torch.all(weights[1:] > 0)


def test_weighted_kl_term_is_differentiable():
    schedule = make_schedule()
    prediction = torch.randn(4, 3, 8, 8, requires_grad=True)
    target = torch.randn_like(prediction)
    t = torch.tensor([1, 4, 10, 20], dtype=torch.long)
    loss = weighted_epsilon_kl_term(prediction, target, t, schedule)
    loss.backward()
    assert loss.ndim == 0
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_simple_epsilon_objective_backpropagates():
    schedule = make_schedule()
    class TinyNoiseModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, kernel_size=1)

        def forward(self, x_t, t):
            return self.conv(x_t)

    model = TinyNoiseModel()
    x0 = torch.randn(5, 3, 8, 8)
    loss = epsilon_prediction_loss(model, x0, schedule)
    loss.backward()
    assert loss.ndim == 0
    assert model.conv.weight.grad is not None
    assert torch.isfinite(model.conv.weight.grad).all()


def test_model_output_shape_mismatch_is_rejected():
    schedule = make_schedule()

    class BadModel(nn.Module):
        def forward(self, x, t):
            return x[:, :1]

    x0 = torch.randn(2, 3, 8, 8)
    try:
        epsilon_prediction_loss(BadModel(), x0, schedule)
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("expected shape mismatch to raise ValueError")


def test_cosine_schedule_is_finite_and_bounded():
    schedule = DiffusionSchedule.cosine(num_timesteps=64)
    assert schedule.num_timesteps == 64
    assert torch.isfinite(schedule.betas).all()
    assert torch.all(schedule.betas > 0)
    assert torch.all(schedule.betas < 1)
    assert torch.all(schedule.alpha_bars[1:] < schedule.alpha_bars[:-1])
