"""DDIM sampler with classifier-free guidance and optional CFG rescaling."""
from __future__ import annotations

import torch
from torch import nn

from .guidance import predict_guided_epsilon


@torch.inference_mode()
def sample_cfg_ddim(
    model: nn.Module,
    schedule: nn.Module,
    labels: torch.Tensor,
    *,
    num_classes: int,
    inference_steps: int = 50,
    eta: float = 0.0,
    guidance_scale: float = 1.0,
    guidance_rescale: float = 0.0,
    initial_noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    clip_denoised: bool = True,
    batch_mode: str = "sequential",
    image_shape: tuple[int, int, int] = (3, 32, 32),
) -> torch.Tensor:
    """Generate class-conditional samples with a Lesson 10 compatible DDIM path."""
    if labels.ndim != 1 or labels.numel() < 1:
        raise ValueError("labels must be a non-empty [B] tensor")
    labels = labels.long()
    if torch.any(labels < 0) or torch.any(labels >= num_classes):
        raise ValueError("requested labels are outside the trained class range")
    total_steps = int(schedule.timesteps)
    if inference_steps < 2 or inference_steps > total_steps:
        raise ValueError("inference_steps must be between 2 and schedule.timesteps")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    if guidance_scale < 0.0:
        raise ValueError("guidance_scale must be >= 0")
    if not 0.0 <= guidance_rescale <= 1.0:
        raise ValueError("guidance_rescale must be in [0, 1]")
    if batch_mode not in {"sequential", "concatenated"}:
        raise ValueError("batch_mode must be 'sequential' or 'concatenated'")

    device = labels.device
    batch_size = labels.shape[0]
    shape = (batch_size, *image_shape)
    if initial_noise is None:
        x = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
    else:
        if tuple(initial_noise.shape) != shape:
            raise ValueError(f"initial_noise must have shape {shape}")
        x = initial_noise.to(device=device, dtype=torch.float32).clone()

    indices = torch.linspace(
        0, total_steps - 1, inference_steps, dtype=torch.float64
    ).round().long()
    if indices.unique().numel() != inference_steps:
        raise RuntimeError("Inference timestep selection produced duplicate indices")

    alpha_bars = schedule.alpha_bars.to(device=device, dtype=torch.float32)
    was_training = model.training
    model.eval()
    try:
        for position in reversed(range(indices.numel())):
            timestep_index = int(indices[position].item())
            previous_index = int(indices[position - 1].item()) if position > 0 else -1
            t = torch.full((batch_size,), timestep_index, device=device, dtype=torch.long)
            eps = predict_guided_epsilon(
                model,
                x,
                t,
                labels,
                num_classes=num_classes,
                guidance_scale=guidance_scale,
                guidance_rescale=guidance_rescale,
                batch_mode=batch_mode,
            ).float()

            alpha_bar_t = alpha_bars[timestep_index]
            alpha_bar_previous = (
                alpha_bars[previous_index]
                if previous_index >= 0
                else torch.ones((), device=device, dtype=torch.float32)
            )
            predicted_x0 = (
                x - torch.sqrt(1.0 - alpha_bar_t) * eps
            ) / torch.sqrt(alpha_bar_t)
            if clip_denoised:
                predicted_x0 = predicted_x0.clamp(-1.0, 1.0)

            ratio = (1.0 - alpha_bar_previous) / (1.0 - alpha_bar_t)
            relative_alpha = 1.0 - alpha_bar_t / alpha_bar_previous
            sigma_squared = (eta ** 2) * ratio * relative_alpha
            sigma_squared = sigma_squared.clamp(min=0.0)
            direction_variance = (
                1.0 - alpha_bar_previous - sigma_squared
            ).clamp(min=0.0)
            x_previous = (
                torch.sqrt(alpha_bar_previous) * predicted_x0
                + torch.sqrt(direction_variance) * eps
            )
            if eta > 0.0 and previous_index >= 0:
                noise = torch.randn(
                    x.shape,
                    device=device,
                    generator=generator,
                    dtype=x.dtype,
                )
                x_previous = x_previous + torch.sqrt(sigma_squared) * noise
            x = x_previous
    finally:
        if was_training:
            model.train()
    return x.clamp(-1.0, 1.0)
