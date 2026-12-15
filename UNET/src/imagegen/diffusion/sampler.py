"""Ancestral DDPM sampler for epsilon-prediction models."""
from __future__ import annotations

import torch
from torch import nn

from .schedule import DDPMSchedule


@torch.no_grad()
def sample_ddpm(
    model: nn.Module,
    schedule: DDPMSchedule,
    shape: tuple[int, int, int, int],
    device: torch.device | str,
    *,
    clip_denoised: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate a batch by running the full ancestral DDPM reverse chain."""
    if len(shape) != 4 or any(int(d) < 1 for d in shape):
        raise ValueError("shape must be a positive [B,C,H,W] tuple")
    device = torch.device(device)
    schedule = schedule.to(device)
    was_training = model.training
    model.eval()
    x = torch.randn(shape, device=device, generator=generator)

    for index in reversed(range(schedule.timesteps)):
        t = torch.full((shape[0],), index, device=device, dtype=torch.long)
        predicted_noise = model(x, t)
        if predicted_noise.shape != x.shape:
            raise RuntimeError("Model prediction shape must match current sample")

        alpha_bar = schedule.alpha_bars[index]
        x0_pred = (x - (1.0 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()
        if clip_denoised:
            x0_pred = x0_pred.clamp(-1.0, 1.0)

        mean = (
            schedule.posterior_mean_coef1[index] * x0_pred
            + schedule.posterior_mean_coef2[index] * x
        )
        if index > 0:
            noise = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
            x = mean + schedule.posterior_variance[index].sqrt() * noise
        else:
            x = mean

    if was_training:
        model.train()
    return x.clamp(-1.0, 1.0)
