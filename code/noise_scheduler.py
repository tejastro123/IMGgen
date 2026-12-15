"""Discrete DDPM forward-process scheduler implemented with PyTorch.

Indexing convention:
    - Mathematical clean sample is x_0.
    - Array index 0 represents the first noising transition (paper step 1).
    - Valid timestep indices are 0, ..., num_steps - 1.

This module implements forward-process quantities only. It does not implement
or train a neural reverse-process model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor


@dataclass(frozen=True)
class NoiseScheduleConfig:
    """Configuration for a discrete variance schedule."""

    num_steps: int = 1000
    schedule_type: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    cosine_offset: float = 0.008
    cosine_beta_max: float = 0.999


class NoiseScheduler:
    """Create DDPM schedules and sample the analytic forward process."""

    def __init__(
        self,
        config: NoiseScheduleConfig = NoiseScheduleConfig(),
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config
        self.num_steps = int(config.num_steps)
        self.device = torch.device(device)
        self._validate_config()
        self._build_schedule()

    def _validate_config(self) -> None:
        if self.num_steps < 2:
            raise ValueError("num_steps must be at least 2")
        if self.config.schedule_type not in {"linear", "cosine"}:
            raise ValueError("schedule_type must be 'linear' or 'cosine'")
        if not (0.0 < self.config.beta_start < self.config.beta_end < 1.0):
            raise ValueError("Require 0 < beta_start < beta_end < 1")
        if not (0.0 < self.config.cosine_offset < 1.0):
            raise ValueError("cosine_offset must be between 0 and 1")
        if not (0.0 < self.config.cosine_beta_max < 1.0):
            raise ValueError("cosine_beta_max must be between 0 and 1")

    def _build_schedule(self) -> None:
        """Build coefficients in float32 for numerically stable bookkeeping."""
        cfg = self.config

        if cfg.schedule_type == "linear":
            betas = torch.linspace(
                cfg.beta_start,
                cfg.beta_end,
                self.num_steps,
                dtype=torch.float32,
                device=self.device,
            )
        else:
            # T+1 cumulative-alpha values are required to obtain T betas.
            time = torch.linspace(
                0,
                self.num_steps,
                self.num_steps + 1,
                dtype=torch.float64,
                device=self.device,
            )
            normalized_time = time / self.num_steps
            angles = (
                (normalized_time + cfg.cosine_offset)
                / (1.0 + cfg.cosine_offset)
                * (math.pi / 2.0)
            )
            f = torch.cos(angles).square()
            alpha_bar_all = f / f[0]
            betas = 1.0 - alpha_bar_all[1:] / alpha_bar_all[:-1]
            betas = betas.clamp(min=1e-8, max=cfg.cosine_beta_max).float()

        if not torch.all((betas > 0.0) & (betas < 1.0)):
            raise RuntimeError("Constructed beta schedule contains values outside (0, 1)")

        self.betas = betas
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=self.device, dtype=torch.float32),
             self.alphas_cumprod[:-1]],
            dim=0,
        )

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(
            (1.0 - self.alphas_cumprod).clamp(min=0.0)
        )
        self.sqrt_recip_alphas = torch.rsqrt(self.alphas)
        self.sqrt_recip_alphas_cumprod = torch.rsqrt(self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(
            (1.0 / self.alphas_cumprod - 1.0).clamp(min=0.0)
        )

        denominator = (1.0 - self.alphas_cumprod).clamp(min=1e-20)
        self.posterior_variance = (
            self.betas
            * (1.0 - self.alphas_cumprod_prev)
            / denominator
        )
        self.posterior_mean_coef1 = (
            self.betas
            * torch.sqrt(self.alphas_cumprod_prev)
            / denominator
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * torch.sqrt(self.alphas)
            / denominator
        )
        # The first code index is mathematical transition t=1. Its exact
        # posterior is a point mass at x_0. Enforce this analytic boundary
        # explicitly to avoid tiny float32 cancellation error in beta/(1-alpha_bar).
        self.posterior_variance[0] = 0.0
        self.posterior_mean_coef1[0] = 1.0
        self.posterior_mean_coef2[0] = 0.0
        self.posterior_log_variance_clipped = torch.log(
            self.posterior_variance.clamp(min=1e-20)
        )

    def to(self, device: torch.device | str) -> "NoiseScheduler":
        """Move all schedule tensors to ``device`` and return ``self``."""
        self.device = torch.device(device)
        for name, value in vars(self).copy().items():
            if isinstance(value, Tensor):
                setattr(self, name, value.to(self.device))
        return self

    @staticmethod
    def _extract(values: Tensor, timesteps: Tensor, reference: Tensor) -> Tensor:
        """Gather one scalar per batch item and reshape for broadcasting."""
        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape [batch_size]")
        if timesteps.shape[0] != reference.shape[0]:
            raise ValueError("timesteps batch size must match reference batch size")
        if timesteps.dtype != torch.long:
            raise TypeError("timesteps must have dtype torch.long")

        indices = timesteps.to(device=values.device)
        if torch.any(indices < 0) or torch.any(indices >= values.shape[0]):
            raise IndexError(f"timesteps must be in [0, {values.shape[0] - 1}]")
        selected = values.gather(0, indices)
        shape = (reference.shape[0],) + (1,) * (reference.ndim - 1)
        return selected.reshape(shape).to(device=reference.device, dtype=reference.dtype)

    def q_sample(
        self,
        x0: Tensor,
        timesteps: Tensor,
        noise: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Sample x_t directly from q(x_t | x_0).

        Args:
            x0: Clean batch, shape [B, C, H, W] or another batched shape.
            timesteps: Long tensor of shape [B], with indices in [0, T-1].
            noise: Optional externally supplied standard Gaussian noise.
            generator: Optional random generator used when ``noise`` is absent.

        Returns:
            Tuple ``(x_t, noise)``. Returning the sampled noise is useful for
            deterministic tests and the epsilon-prediction objective in later lessons.
        """
        if x0.ndim < 2:
            raise ValueError("x0 must include a batch dimension and feature dimensions")
        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape [batch_size]")
        if timesteps.shape[0] != x0.shape[0]:
            raise ValueError("timesteps batch size must match x0 batch size")

        self.to(x0.device)
        if noise is None:
            noise = torch.randn(
                x0.shape,
                dtype=x0.dtype,
                device=x0.device,
                generator=generator,
            )
        elif noise.shape != x0.shape:
            raise ValueError("noise must have exactly the same shape as x0")
        else:
            noise = noise.to(device=x0.device, dtype=x0.dtype)

        sqrt_alpha_bar = self._extract(
            self.sqrt_alphas_cumprod, timesteps, x0
        )
        sqrt_one_minus = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x0
        )
        xt = sqrt_alpha_bar * x0 + sqrt_one_minus * noise
        return xt, noise

    def q_posterior(
        self,
        x0: Tensor,
        xt: Tensor,
        timesteps: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return exact q(x_{t-1} | x_t, x_0) parameters.

        The returned variance is mathematically zero at code index 0 (the first
        forward transition). The third return value is a numerically clipped log
        variance for use in objectives that require a finite logarithm.
        """
        if x0.shape != xt.shape:
            raise ValueError("x0 and xt must have the same shape")
        self.to(x0.device)

        coef1 = self._extract(self.posterior_mean_coef1, timesteps, x0)
        coef2 = self._extract(self.posterior_mean_coef2, timesteps, x0)
        variance = self._extract(self.posterior_variance, timesteps, x0)
        log_variance = self._extract(
            self.posterior_log_variance_clipped, timesteps, x0
        )
        mean = coef1 * x0 + coef2 * xt
        return mean, variance, log_variance

    def nominal_snr(self) -> Tensor:
        """Return alpha_bar / (1 - alpha_bar) for each code timestep."""
        return self.alphas_cumprod / (1.0 - self.alphas_cumprod).clamp(min=1e-20)

    def schedule_summary(self, code_indices: Sequence[int] = (0, 99, 499, 999)) -> list[dict]:
        """Return selected schedule values as plain Python numbers."""
        rows = []
        for index in code_indices:
            if not 0 <= index < self.num_steps:
                continue
            rows.append(
                {
                    "code_index": int(index),
                    "paper_timestep": int(index + 1),
                    "beta": float(self.betas[index].item()),
                    "alpha_bar": float(self.alphas_cumprod[index].item()),
                    "nominal_snr": float(self.nominal_snr()[index].item()),
                }
            )
        return rows
