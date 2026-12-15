"""Minimal DDPM variance schedule for Lesson 04's end-to-end training check."""
from __future__ import annotations

import torch
from torch import nn


class LinearNoiseSchedule(nn.Module):
    """Linear beta schedule with 0-based tensor indices.

    Tensor index 0 represents the first noising transition (paper timestep 1).
    x_0 is always the clean image and is not a schedule index.
    """

    def __init__(self, num_timesteps: int = 1000,
                 beta_start: float = 1e-4, beta_end: float = 2e-2) -> None:
        super().__init__()
        if num_timesteps < 2:
            raise ValueError("num_timesteps must be >= 2")
        if not (0.0 < beta_start < beta_end < 1.0):
            raise ValueError("require 0 < beta_start < beta_end < 1")
        betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.num_timesteps = int(num_timesteps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    @staticmethod
    def extract(values: torch.Tensor, timesteps: torch.Tensor,
                target_ndim: int) -> torch.Tensor:
        gathered = values.gather(0, timesteps)
        return gathered.reshape(timesteps.shape[0], *([1] * (target_ndim - 1)))

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor,
                  timesteps: torch.Tensor) -> torch.Tensor:
        if x0.shape != noise.shape:
            raise ValueError("x0 and noise must have identical shapes")
        if timesteps.ndim != 1 or timesteps.shape[0] != x0.shape[0]:
            raise ValueError("timesteps must have shape [batch]")
        if timesteps.numel() and (torch.any(timesteps < 0) or torch.any(timesteps >= self.num_timesteps)):
            raise ValueError("timestep index out of range")
        a_bar = self.extract(self.alpha_bars, timesteps, x0.ndim)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise
