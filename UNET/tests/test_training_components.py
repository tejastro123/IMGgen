import torch
from torch import nn

from src.imagegen.diffusion import DDPMSchedule, sample_ddpm
from src.imagegen.models import DiffusionUNet
from src.imagegen.training import ExponentialMovingAverage, ddpm_epsilon_loss
from src.imagegen.training.checkpoint import load_checkpoint, save_checkpoint


class ZeroPredictor(nn.Module):
    def forward(self, x, t):
        return torch.zeros_like(x)


def tiny_model():
    return DiffusionUNet(
        in_channels=3, base_channels=8, channel_mults=(1, 2),
        num_res_blocks=1, attention_levels=(1,), num_heads=2, time_dim=32,
    )


def test_schedule_shapes_and_noise_identity():
    schedule = DDPMSchedule(timesteps=8)
    x0 = torch.randn(2, 3, 32, 32)
    noise = torch.randn_like(x0)
    t = torch.tensor([0, 7])
    xt, returned_noise = schedule.q_sample(x0, t, noise)
    assert xt.shape == x0.shape
    assert torch.equal(returned_noise, noise)


def test_schedule_posterior_boundary_is_zero():
    schedule = DDPMSchedule(timesteps=8)
    assert schedule.posterior_variance[0].item() == 0.0
    assert torch.isfinite(schedule.posterior_mean_coef1).all()


def test_epsilon_loss_backpropagates():
    model = tiny_model()
    schedule = DDPMSchedule(timesteps=16)
    x0 = torch.randn(2, 3, 32, 32)
    loss = ddpm_epsilon_loss(model, x0, schedule)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.parameters())


def test_ema_tracks_parameters_without_gradients():
    model = nn.Linear(4, 3)
    ema = ExponentialMovingAverage(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(2.0)
    ema.update(model)
    for source, averaged in zip(model.parameters(), ema.model.parameters()):
        assert torch.allclose(averaged, source - 1.0, atol=1e-6)
        assert averaged.requires_grad is False


def test_sampler_returns_finite_images_and_restores_mode():
    schedule = DDPMSchedule(timesteps=4)
    model = ZeroPredictor()
    model.train()
    generator = torch.Generator().manual_seed(3)
    samples = sample_ddpm(model, schedule, (2, 3, 8, 8), "cpu", generator=generator)
    assert samples.shape == (2, 3, 8, 8)
    assert torch.isfinite(samples).all()
    assert samples.min() >= -1 and samples.max() <= 1
    assert model.training is True


def test_checkpoint_round_trip(tmp_path):
    model = nn.Linear(3, 2)
    ema = ExponentialMovingAverage(model, 0.9)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))
    path = tmp_path / "checkpoint.pt"
    config = {"model": {"kind": "test"}}
    save_checkpoint(path, model=model, ema=ema, optimizer=optimizer, scaler=scaler,
                    optimizer_step=12, epoch=2, config=config, scheduler=lr_scheduler)
    model2 = nn.Linear(3, 2)
    ema2 = ExponentialMovingAverage(model2, 0.9)
    optimizer2 = torch.optim.AdamW(model2.parameters())
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    lr_scheduler2 = torch.optim.lr_scheduler.LambdaLR(optimizer2, lambda step: 1.0 / (step + 1))
    step, epoch, loaded_config = load_checkpoint(
        path, model=model2, ema=ema2, optimizer=optimizer2, scaler=scaler2, device="cpu", scheduler=lr_scheduler2
    )
    assert (step, epoch) == (12, 2)
    assert loaded_config == config
    for a, b in zip(model.parameters(), model2.parameters()):
        assert torch.equal(a, b)
