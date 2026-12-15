"""DDPM forward process and epsilon-prediction objectives.

Indexing convention
-------------------
The clean image is x_0. Tensor index 0 represents the first noising
transition (paper timestep t=1); index T-1 represents paper timestep T.

This module intentionally implements the fixed-variance DDPM objectives
used in the early IMAGEGEN-AI research curriculum. It is not a complete
reverse sampler or production training framework.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class DiffusionSchedule(nn.Module):
    """Fixed DDPM variance schedule and derived coefficients.

    Parameters
    ----------
    betas:
        One-dimensional tensor with values strictly between zero and one.
        The first element is beta_1 in paper notation.
    """

    def __init__(self, betas: Tensor) -> None:
        super().__init__()
        if not isinstance(betas, Tensor):
            raise TypeError("betas must be a torch.Tensor")
        if betas.ndim != 1 or betas.numel() < 2:
            raise ValueError("betas must be 1-D and contain at least two values")
        betas = betas.detach().to(dtype=torch.float32)
        if not torch.isfinite(betas).all():
            raise ValueError("betas must contain only finite values")
        if not torch.all((betas > 0) & (betas < 1)):
            raise ValueError("every beta must be strictly between 0 and 1")

        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat(
            [torch.ones(1, dtype=betas.dtype, device=betas.device), alpha_bars[:-1]]
        )
        one_minus_alpha_bars = 1.0 - alpha_bars
        posterior_variance = betas * (1.0 - alpha_bars_prev) / one_minus_alpha_bars

        # At code index 0 (paper t=1), q(x_0 | x_1, x_0) is a point mass
        # at the clean image. Its posterior variance is exactly zero.
        posterior_variance[0] = 0.0

        self.num_timesteps = int(betas.numel())
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alpha_bars_prev", alpha_bars_prev)
        self.register_buffer("sqrt_alphas", torch.sqrt(alphas))
        self.register_buffer("sqrt_recip_alphas", torch.rsqrt(alphas))
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(one_minus_alpha_bars))
        self.register_buffer("posterior_variance", posterior_variance)
        posterior_mean_coef1 = betas * torch.sqrt(alpha_bars_prev) / one_minus_alpha_bars
        posterior_mean_coef2 = torch.sqrt(alphas) * (1.0 - alpha_bars_prev) / one_minus_alpha_bars
        # Enforce the exact first-step posterior boundary rather than relying
        # on cancellation of nearby float32 values (1 - alpha_1 ~= beta_1).
        posterior_mean_coef1[0] = 1.0
        posterior_mean_coef2[0] = 0.0
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    @classmethod
    def linear(
        cls,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        *,
        device: torch.device | str | None = None,
    ) -> "DiffusionSchedule":
        """Create the original-style linearly spaced beta schedule."""
        if num_timesteps < 2:
            raise ValueError("num_timesteps must be at least 2")
        if not (0.0 < beta_start < beta_end < 1.0):
            raise ValueError("require 0 < beta_start < beta_end < 1")
        betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        return cls(betas)

    @classmethod
    def cosine(
        cls,
        num_timesteps: int = 1000,
        offset: float = 0.008,
        max_beta: float = 0.999,
        *,
        device: torch.device | str | None = None,
    ) -> "DiffusionSchedule":
        """Create the cosine cumulative-alpha schedule from Improved DDPM.

        The offset prevents the schedule from starting with an excessively
        small beta. Betas are clipped to max_beta for numerical stability.
        """
        if num_timesteps < 2:
            raise ValueError("num_timesteps must be at least 2")
        if offset < 0 or not (0.0 < max_beta < 1.0):
            raise ValueError("offset must be >= 0 and max_beta must be in (0, 1)")
        steps = torch.arange(num_timesteps + 1, dtype=torch.float64, device=device)
        f = torch.cos(((steps / num_timesteps + offset) / (1.0 + offset)) * torch.pi / 2) ** 2
        alpha_bar = f / f[0]
        betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
        betas = betas.clamp(min=1e-8, max=max_beta).to(torch.float32)
        return cls(betas)

    @property
    def device(self) -> torch.device:
        return self.betas.device


def _validate_timesteps(t: Tensor, batch_size: int, schedule: DiffusionSchedule) -> None:
    if t.ndim != 1 or t.shape[0] != batch_size:
        raise ValueError(f"t must have shape [{batch_size}]")
    if t.dtype not in (torch.int32, torch.int64):
        raise TypeError("t must use an integer dtype")
    if torch.any(t < 0) or torch.any(t >= schedule.num_timesteps):
        raise ValueError("t contains an index outside the diffusion schedule")


def extract(values: Tensor, t: Tensor, target_shape: torch.Size | tuple[int, ...]) -> Tensor:
    """Gather one scalar per batch item and reshape for tensor broadcasting."""
    if len(target_shape) < 1:
        raise ValueError("target_shape must include a batch dimension")
    if t.ndim != 1 or t.shape[0] != target_shape[0]:
        raise ValueError("t batch dimension must match target_shape")
    gathered = values.to(device=t.device).gather(0, t.long())
    return gathered.reshape(t.shape[0], *([1] * (len(target_shape) - 1)))


def q_sample(
    x0: Tensor,
    t: Tensor,
    schedule: DiffusionSchedule,
    noise: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample x_t directly from q(x_t | x_0) using the closed form."""
    _validate_timesteps(t, x0.shape[0], schedule)
    if noise is None:
        noise = torch.randn_like(x0)
    if noise.shape != x0.shape:
        raise ValueError("noise must have the same shape as x0")
    sqrt_ab = extract(schedule.sqrt_alpha_bars, t, x0.shape)
    sqrt_one_minus_ab = extract(schedule.sqrt_one_minus_alpha_bars, t, x0.shape)
    return sqrt_ab * x0 + sqrt_one_minus_ab * noise, noise


def predict_x0_from_epsilon(
    x_t: Tensor, t: Tensor, epsilon_pred: Tensor, schedule: DiffusionSchedule
) -> Tensor:
    """Recover the model's clean-image estimate from epsilon prediction."""
    if x_t.shape != epsilon_pred.shape:
        raise ValueError("x_t and epsilon_pred must have identical shapes")
    _validate_timesteps(t, x_t.shape[0], schedule)
    sqrt_ab = extract(schedule.sqrt_alpha_bars, t, x_t.shape)
    sqrt_one_minus_ab = extract(schedule.sqrt_one_minus_alpha_bars, t, x_t.shape)
    return (x_t - sqrt_one_minus_ab * epsilon_pred) / sqrt_ab


def predict_epsilon_from_x0(
    x_t: Tensor, t: Tensor, x0_pred: Tensor, schedule: DiffusionSchedule
) -> Tensor:
    """Convert a clean-image estimate to an equivalent epsilon estimate."""
    if x_t.shape != x0_pred.shape:
        raise ValueError("x_t and x0_pred must have identical shapes")
    _validate_timesteps(t, x_t.shape[0], schedule)
    sqrt_ab = extract(schedule.sqrt_alpha_bars, t, x_t.shape)
    sqrt_one_minus_ab = extract(schedule.sqrt_one_minus_alpha_bars, t, x_t.shape)
    return (x_t - sqrt_ab * x0_pred) / sqrt_one_minus_ab


def q_posterior(
    x0: Tensor, x_t: Tensor, t: Tensor, schedule: DiffusionSchedule
) -> tuple[Tensor, Tensor]:
    """Return mean and variance of q(x_{t-1} | x_t, x_0).

    The first code index is the paper's t=1 boundary: mean=x0 and variance=0.
    """
    if x0.shape != x_t.shape:
        raise ValueError("x0 and x_t must have identical shapes")
    _validate_timesteps(t, x0.shape[0], schedule)
    coef1 = extract(schedule.posterior_mean_coef1, t, x_t.shape)
    coef2 = extract(schedule.posterior_mean_coef2, t, x_t.shape)
    variance = extract(schedule.posterior_variance, t, x_t.shape)
    return coef1 * x0 + coef2 * x_t, variance


def model_mean_from_epsilon(
    x_t: Tensor, t: Tensor, epsilon_pred: Tensor, schedule: DiffusionSchedule
) -> Tensor:
    """DDPM reverse mean parameterized by predicted Gaussian noise."""
    if x_t.shape != epsilon_pred.shape:
        raise ValueError("x_t and epsilon_pred must have identical shapes")
    _validate_timesteps(t, x_t.shape[0], schedule)
    beta_t = extract(schedule.betas, t, x_t.shape)
    sqrt_recip_alpha = extract(schedule.sqrt_recip_alphas, t, x_t.shape)
    sqrt_one_minus_ab = extract(schedule.sqrt_one_minus_alpha_bars, t, x_t.shape)
    return sqrt_recip_alpha * (
        x_t - (beta_t / sqrt_one_minus_ab) * epsilon_pred
    )


def epsilon_vlb_weights(
    schedule: DiffusionSchedule,
    variance_type: Literal["beta", "posterior"] = "posterior",
) -> Tensor:
    """Return epsilon-MSE coefficients for Gaussian KL terms (paper t >= 2).

    Code index 0 corresponds to paper t=1 and belongs to the decoder term L_0,
    not the Gaussian KL sum. Its returned weight is therefore exactly zero.
    This helper does not calculate the complete VLB or decoder likelihood.
    """
    if variance_type == "beta":
        sigma2 = schedule.betas
    elif variance_type == "posterior":
        sigma2 = schedule.posterior_variance
    else:
        raise ValueError("variance_type must be 'beta' or 'posterior'")

    weights = torch.zeros_like(schedule.betas)
    valid = torch.arange(schedule.num_timesteps, device=schedule.device) > 0
    numerator = schedule.betas[valid].square()
    denominator = (
        2.0
        * sigma2[valid]
        * schedule.alphas[valid]
        * (1.0 - schedule.alpha_bars[valid])
    )
    weights[valid] = numerator / denominator
    return weights


def epsilon_prediction_loss(
    model: nn.Module,
    x0: Tensor,
    schedule: DiffusionSchedule,
    *,
    timesteps: Tensor | None = None,
    noise: Tensor | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> Tensor:
    """Compute Ho et al.'s simplified uniform-timestep epsilon objective.

    The model contract is model(x_t, t) -> predicted noise with the same shape
    as x_t. Timesteps passed to the model are zero-based integer indices.
    """
    batch_size = x0.shape[0]
    if timesteps is None:
        timesteps = torch.randint(
            low=0,
            high=schedule.num_timesteps,
            size=(batch_size,),
            device=x0.device,
            dtype=torch.long,
        )
    else:
        timesteps = timesteps.to(device=x0.device, dtype=torch.long)
    _validate_timesteps(timesteps, batch_size, schedule)

    x_t, noise = q_sample(x0, timesteps, schedule, noise)
    epsilon_pred = model(x_t, timesteps)
    if epsilon_pred.shape != noise.shape:
        raise ValueError(
            f"model output shape {tuple(epsilon_pred.shape)} does not match "
            f"noise target shape {tuple(noise.shape)}"
        )

    per_example = F.mse_loss(epsilon_pred, noise, reduction="none")
    per_example = per_example.flatten(start_dim=1).mean(dim=1)
    if reduction == "mean":
        return per_example.mean()
    if reduction == "sum":
        return per_example.sum()
    if reduction == "none":
        return per_example
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")


def weighted_epsilon_kl_term(
    epsilon_pred: Tensor,
    epsilon_target: Tensor,
    t: Tensor,
    schedule: DiffusionSchedule,
    *,
    variance_type: Literal["beta", "posterior"] = "posterior",
    reduction: Literal["mean", "none"] = "mean",
) -> Tensor:
    """Compute the theta-dependent Gaussian-KL epsilon term for t >= 2.

    This is one weighted KL contribution, not the complete VLB. Samples at
    code index 0 (paper t=1) are rejected because L_0 is a decoder likelihood.
    """
    if epsilon_pred.shape != epsilon_target.shape:
        raise ValueError("prediction and target must have identical shapes")
    _validate_timesteps(t, epsilon_pred.shape[0], schedule)
    if torch.any(t == 0):
        raise ValueError("weighted Gaussian KL term requires paper timestep t >= 2")
    weights = extract(epsilon_vlb_weights(schedule, variance_type), t, epsilon_pred.shape)
    per_example = ((epsilon_pred - epsilon_target).square() * weights).flatten(1).sum(1)
    if reduction == "mean":
        return per_example.mean()
    if reduction == "none":
        return per_example
    raise ValueError("reduction must be 'mean' or 'none'")
