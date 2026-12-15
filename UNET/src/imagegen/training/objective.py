"""Simplified DDPM epsilon-prediction objective."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from imagegen.diffusion.schedule import DDPMSchedule


def ddpm_epsilon_loss(
    model: nn.Module,
    x0: torch.Tensor,
    schedule: DDPMSchedule,
    timesteps: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size = x0.shape[0]
    device = x0.device
    if timesteps is None:
        timesteps = torch.randint(0, schedule.timesteps, (batch_size,), device=device)
    noisy, target_noise = schedule.q_sample(x0, timesteps, noise=noise)
    predicted_noise = model(noisy, timesteps)
    if predicted_noise.shape != target_noise.shape:
        raise RuntimeError(
            f"Model output {tuple(predicted_noise.shape)} does not match target {tuple(target_noise.shape)}"
        )
    return F.mse_loss(predicted_noise.float(), target_noise.float())
