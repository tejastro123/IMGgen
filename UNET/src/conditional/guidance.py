"""Classifier-free guidance (CFG) for epsilon-prediction diffusion models.

The scale convention matches Lesson 10:
    eps_cfg = eps_uncond + scale * (eps_cond - eps_uncond)
Therefore scale=0 is unconditional, scale=1 is conditional, and scale>1
extrapolates beyond the conditional prediction.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def combine_cfg_predictions(
    unconditional_prediction: torch.Tensor,
    conditional_prediction: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """Combine unconditional and conditional predictions using Lesson 10's convention."""
    if unconditional_prediction.shape != conditional_prediction.shape:
        raise ValueError("conditional and unconditional predictions must have identical shapes")
    if not math.isfinite(float(guidance_scale)) or guidance_scale < 0.0:
        raise ValueError("guidance_scale must be finite and >= 0")
    return unconditional_prediction + float(guidance_scale) * (
        conditional_prediction - unconditional_prediction
    )


def rescale_guided_prediction(
    guided_prediction: torch.Tensor,
    conditional_prediction: torch.Tensor,
    guidance_rescale: float,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Rescale per-sample prediction standard deviation toward the conditional one.

    This is a practical CFG-rescale variant. It computes statistics across all
    non-batch dimensions and blends the standard-deviation-matched prediction
    with the original guided prediction. It is not dynamic thresholding.
    """
    if guided_prediction.shape != conditional_prediction.shape:
        raise ValueError("guided and conditional predictions must have identical shapes")
    if guided_prediction.ndim < 2:
        raise ValueError("predictions must include a batch axis and at least one feature axis")
    if not 0.0 <= guidance_rescale <= 1.0:
        raise ValueError("guidance_rescale must be in [0, 1]")
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    if guidance_rescale == 0.0:
        return guided_prediction

    reduce_dims = tuple(range(1, guided_prediction.ndim))
    guided_std = guided_prediction.float().std(
        dim=reduce_dims, keepdim=True, unbiased=False
    )
    conditional_std = conditional_prediction.float().std(
        dim=reduce_dims, keepdim=True, unbiased=False
    )
    rescaled = guided_prediction.float() * (
        conditional_std / guided_std.clamp_min(eps)
    )
    blended = (
        float(guidance_rescale) * rescaled
        + (1.0 - float(guidance_rescale)) * guided_prediction.float()
    )
    return blended.to(dtype=guided_prediction.dtype)


def predict_guided_epsilon(
    model: nn.Module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_classes: int,
    guidance_scale: float,
    guidance_rescale: float = 0.0,
    batch_mode: str = "sequential",
) -> torch.Tensor:
    """Predict CFG epsilon with sequential or concatenated model evaluations.

    Sequential mode uses two smaller forwards and is the memory-conservative
    default for GPUs with limited VRAM. Concatenated mode uses one forward with
    a doubled batch and may be faster on some devices at the cost of memory.
    """
    if x.ndim != 4:
        raise ValueError("x must have shape [B,C,H,W]")
    batch_size = x.shape[0]
    if timesteps.ndim != 1 or timesteps.shape[0] != batch_size:
        raise ValueError("timesteps must have shape [B]")
    if labels.ndim != 1 or labels.shape[0] != batch_size:
        raise ValueError("labels must have shape [B]")
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    labels = labels.to(device=x.device, dtype=torch.long)
    timesteps = timesteps.to(device=x.device, dtype=torch.long)
    if torch.any(labels < 0) or torch.any(labels >= num_classes):
        raise ValueError("labels must be in [0, num_classes-1]")
    if batch_mode not in {"sequential", "concatenated"}:
        raise ValueError("batch_mode must be 'sequential' or 'concatenated'")

    null_labels = torch.full_like(labels, int(num_classes))
    if batch_mode == "sequential":
        eps_uncond = model(x, timesteps, null_labels).float()
        eps_cond = model(x, timesteps, labels).float()
    else:
        x_pair = torch.cat([x, x], dim=0)
        t_pair = torch.cat([timesteps, timesteps], dim=0)
        y_pair = torch.cat([null_labels, labels], dim=0)
        predictions = model(x_pair, t_pair, y_pair).float()
        eps_uncond, eps_cond = predictions.chunk(2, dim=0)

    eps_guided = combine_cfg_predictions(eps_uncond, eps_cond, guidance_scale)
    # Keep scale=0 exactly unconditional; rescaling is meaningful for guided output.
    if guidance_scale > 0.0 and guidance_rescale > 0.0:
        eps_guided = rescale_guided_prediction(
            eps_guided, eps_cond, guidance_rescale
        )
    return eps_guided
