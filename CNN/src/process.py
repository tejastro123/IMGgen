"""Minimal DDPM forward-process utilities used by the Lesson 05 smoke experiment."""
from __future__ import annotations
import torch


def make_beta_schedule(num_steps: int, schedule: str = "linear", beta_start: float = 1e-4,
                       beta_end: float = 2e-2, cosine_s: float = 0.008) -> torch.Tensor:
    if num_steps < 2:
        raise ValueError("num_steps must be at least 2")
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)
    if schedule == "cosine":
        steps = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
        f = torch.cos(((steps + cosine_s) / (1 + cosine_s)) * torch.pi / 2).square()
        alpha_bar = f / f[0]
        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        return betas.clamp(1e-8, 0.999).float()
    raise ValueError("schedule must be 'linear' or 'cosine'")


def q_sample(x0: torch.Tensor, timesteps: torch.Tensor, betas: torch.Tensor,
             noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample x_t directly using the closed-form DDPM forward marginal."""
    if x0.ndim != 4:
        raise ValueError("x0 must have shape [B,C,H,W]")
    if timesteps.shape != (x0.shape[0],):
        raise ValueError("timesteps must have shape [B]")
    if noise is None:
        noise = torch.randn_like(x0)
    if noise.shape != x0.shape:
        raise ValueError("noise must have the same shape as x0")
    betas = betas.to(device=x0.device, dtype=x0.dtype)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)
    t = timesteps.to(device=x0.device, dtype=torch.long)
    if torch.any(t < 0) or torch.any(t >= betas.numel()):
        raise ValueError("timestep index out of range")
    a_bar_t = alpha_bar.gather(0, t).view(-1, 1, 1, 1)
    xt = a_bar_t.sqrt() * x0 + (1.0 - a_bar_t).sqrt() * noise
    return xt, noise


def epsilon_mse_loss(model, x0: torch.Tensor, timesteps: torch.Tensor,
                     betas: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
    xt, target_noise = q_sample(x0, timesteps, betas, noise)
    predicted_noise = model(xt, timesteps)
    if predicted_noise.shape != target_noise.shape:
        raise RuntimeError("model output must match the input/noise tensor shape")
    return torch.nn.functional.mse_loss(predicted_noise, target_noise)
