"""Simplified DDPM epsilon-prediction objective."""
from __future__ import annotations

import torch
from torch import nn

from src.schedule import LinearNoiseSchedule


def epsilon_prediction_loss(
    model: nn.Module,
    x0: torch.Tensor,
    schedule: LinearNoiseSchedule,
    timesteps: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute E[||epsilon - epsilon_theta(x_t,t)||^2].

    If timesteps/noise are omitted, they are sampled independently. The
    returned dictionary exposes tensors useful for debugging and diagnostics.
    """
    batch_size = x0.shape[0]
    device = x0.device
    if timesteps is None:
        timesteps = torch.randint(0, schedule.num_timesteps, (batch_size,), device=device)
    else:
        timesteps = timesteps.to(device=device, dtype=torch.long)
    if noise is None:
        noise = torch.randn_like(x0)
    x_t = schedule.add_noise(x0, noise, timesteps)
    predicted_noise = model(x_t, timesteps)
    if predicted_noise.shape != noise.shape:
        raise RuntimeError(
            f"model output shape {tuple(predicted_noise.shape)} does not match "
            f"noise shape {tuple(noise.shape)}"
        )
    loss = torch.nn.functional.mse_loss(predicted_noise, noise)
    return loss, {
        "x_t": x_t,
        "noise": noise,
        "predicted_noise": predicted_noise,
        "timesteps": timesteps,
    }
