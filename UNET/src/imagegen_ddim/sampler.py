"""Denoising Diffusion Implicit Models (DDIM) sampler.

Compatible with the Lesson 07 epsilon-prediction DiffusionUNet and DDPMSchedule.
Code timestep index 0 is the first noising transition; index T-1 is the
most heavily noised state. The clean destination is represented by index -1
with cumulative alpha equal to one.
"""
from __future__ import annotations

from typing import Literal

import torch
from torch import nn


Spacing = Literal["uniform"]


def make_inference_timesteps(
    training_timesteps: int,
    inference_steps: int,
    *,
    spacing: Spacing = "uniform",
) -> torch.Tensor:
    """Return ascending, zero-based training indices for an inference path.

    The returned tensor always includes 0 and training_timesteps - 1.
    Sampling traverses this sequence in reverse.
    """
    if training_timesteps < 2:
        raise ValueError("training_timesteps must be >= 2")
    if not 2 <= inference_steps <= training_timesteps:
        raise ValueError("inference_steps must be in [2, training_timesteps]")
    if spacing != "uniform":
        raise ValueError("Only uniform timestep spacing is currently supported")

    indices = torch.linspace(
        0,
        training_timesteps - 1,
        steps=inference_steps,
        dtype=torch.float64,
    ).round().long()
    if indices.unique().numel() != inference_steps:
        raise RuntimeError("Timestep selection produced duplicate indices")
    return indices


@torch.inference_mode()
def sample_ddim(
    model: nn.Module,
    schedule: nn.Module,
    shape: tuple[int, int, int, int],
    device: torch.device | str,
    *,
    inference_steps: int = 50,
    eta: float = 0.0,
    clip_denoised: bool = True,
    spacing: Spacing = "uniform",
    generator: torch.Generator | None = None,
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate samples using a subsampled DDIM reverse trajectory.

    Args:
        model: Epsilon-prediction model called as model(x_t, timestep_batch).
        schedule: Lesson 07 DDPMSchedule with ``timesteps`` and ``alpha_bars``.
        shape: Output shape [batch, channels, height, width].
        device: CPU or CUDA device.
        inference_steps: Number of denoising model evaluations.
        eta: Stochasticity parameter. 0 is deterministic; 1 uses the
            DDPM-compatible variance for adjacent steps and its generalized
            counterpart for skipped steps.
        clip_denoised: Clamp predicted clean images to [-1, 1].
        spacing: Currently supports uniform spacing over training indices.
        generator: Optional RNG, which must be created for the same device.
        initial_noise: Optional x_T tensor, useful for controlled comparisons.

    Returns:
        Tensor with shape ``shape`` and values clamped to [-1, 1].
    """
    if len(shape) != 4 or any(int(dim) < 1 for dim in shape):
        raise ValueError("shape must be a positive [B,C,H,W] tuple")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    if not hasattr(schedule, "alpha_bars") or not hasattr(schedule, "timesteps"):
        raise TypeError("schedule must expose alpha_bars and timesteps")

    device = torch.device(device)
    total_steps = int(schedule.timesteps)
    indices = make_inference_timesteps(total_steps, inference_steps, spacing=spacing)
    alpha_bars = schedule.alpha_bars.to(device=device, dtype=torch.float32)

    if initial_noise is None:
        x = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
    else:
        if tuple(initial_noise.shape) != tuple(shape):
            raise ValueError("initial_noise must have the requested shape")
        x = initial_noise.to(device=device, dtype=torch.float32).clone()

    was_training = model.training
    model.eval()
    try:
        # indices are ascending; reverse them to start at the noisiest selected state.
        for position in reversed(range(indices.numel())):
            timestep_index = int(indices[position].item())
            previous_index = int(indices[position - 1].item()) if position > 0 else -1

            t = torch.full(
                (shape[0],), timestep_index, device=device, dtype=torch.long
            )
            predicted_noise = model(x, t).float()
            if predicted_noise.shape != x.shape:
                raise RuntimeError(
                    "Model prediction shape must match current sample: "
                    f"{tuple(predicted_noise.shape)} != {tuple(x.shape)}"
                )

            alpha_bar_t = alpha_bars[timestep_index]
            alpha_bar_previous = (
                alpha_bars[previous_index]
                if previous_index >= 0
                else torch.ones((), device=device, dtype=torch.float32)
            )

            # x0 estimate from the epsilon-prediction parameterization.
            predicted_x0 = (
                x - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise
            ) / torch.sqrt(alpha_bar_t)
            if clip_denoised:
                predicted_x0 = predicted_x0.clamp(-1.0, 1.0)

            # DDIM variance for a possibly skipped transition t -> previous.
            ratio = (1.0 - alpha_bar_previous) / (1.0 - alpha_bar_t)
            relative_alpha = 1.0 - (alpha_bar_t / alpha_bar_previous)
            sigma_squared = (eta ** 2) * ratio * relative_alpha
            sigma_squared = sigma_squared.clamp(min=0.0)

            direction_variance = (
                1.0 - alpha_bar_previous - sigma_squared
            ).clamp(min=0.0)

            x_previous = (
                torch.sqrt(alpha_bar_previous) * predicted_x0
                + torch.sqrt(direction_variance) * predicted_noise
            )

            if eta > 0.0 and previous_index >= 0:
                noise = torch.randn(
                    shape, device=device, dtype=x.dtype, generator=generator
                )
                x_previous = x_previous + torch.sqrt(sigma_squared) * noise

            x = x_previous
    finally:
        if was_training:
            model.train()

    return x.clamp(-1.0, 1.0)
