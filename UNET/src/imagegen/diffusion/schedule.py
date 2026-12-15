"""DDPM forward schedule and posterior coefficients.

Code timesteps are zero-based: index 0 denotes the first noising transition
from the clean x_0 image to x_1 in paper notation.
"""
from __future__ import annotations

import torch
from torch import nn


class DDPMSchedule(nn.Module):
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        schedule: str = "linear",
    ) -> None:
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be >= 2")
        if not 0.0 < beta_start < beta_end < 1.0:
            raise ValueError("Require 0 < beta_start < beta_end < 1")
        if schedule not in {"linear", "cosine"}:
            raise ValueError("schedule must be 'linear' or 'cosine'")

        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        else:
            # Nichol & Dhariwal cosine cumulative-alpha schedule, discretized.
            s = 0.008
            steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
            f = torch.cos(((steps + s) / (1 + s)) * torch.pi / 2) ** 2
            alpha_bar = f / f[0]
            betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
            betas = betas.clamp(min=1e-8, max=0.999).float()

        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat([torch.ones(1), alpha_bars[:-1]])
        posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)
        posterior_mean_coef1 = betas * alpha_bars_prev.sqrt() / (1.0 - alpha_bars)
        posterior_mean_coef2 = (1.0 - alpha_bars_prev) * alphas.sqrt() / (1.0 - alpha_bars)

        self.timesteps = int(timesteps)
        self.schedule_name = schedule
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alpha_bars_prev", alpha_bars_prev)
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=0.0))
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x0.ndim != 4:
            raise ValueError("x0 must have shape [B,C,H,W]")
        if t.ndim != 1 or t.shape[0] != x0.shape[0]:
            raise ValueError("t must have shape [B] matching x0 batch size")
        if t.dtype != torch.long:
            t = t.long()
        if torch.any(t < 0) or torch.any(t >= self.timesteps):
            raise ValueError("timestep index outside schedule")
        if noise is None:
            noise = torch.randn_like(x0)
        if noise.shape != x0.shape:
            raise ValueError("noise must have the same shape as x0")
        alpha_bar = self.alpha_bars.to(device=x0.device)[t].view(-1, 1, 1, 1)
        noisy = alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise
