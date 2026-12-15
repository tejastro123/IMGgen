"""Interpolation utilities for Gaussian diffusion starting states.

These functions interpolate in the *initial noise space* of a pixel-space
DDPM/DDIM model. They do not imply that the model has a disentangled semantic
latent representation.
"""
from __future__ import annotations

import torch


def linear_interpolate(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    """Linearly interpolate tensors a and b at t in [0, 1]."""
    _validate_pair(a, b, t)
    return (1.0 - float(t)) * a + float(t) * b


def spherical_interpolate(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float,
    *,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Spherical interpolation (SLERP) per batch item.

    The direction follows the great-circle arc between flattened noise vectors.
    Their radii are linearly interpolated. This handles the small difference in
    norms normally present in independently sampled Gaussian vectors.

    Args:
        a, b: Equal-shaped tensors, normally [B,C,H,W] Gaussian noise.
        t: Interpolation fraction in [0,1].
        eps: Numerical stability threshold.
    """
    _validate_pair(a, b, t)
    if float(t) == 0.0:
        return a.clone()
    if float(t) == 1.0:
        return b.clone()
    if a.ndim < 2:
        raise ValueError("Expected a batch dimension and at least one feature dimension")

    original_shape = a.shape
    a_flat = a.float().reshape(a.shape[0], -1)
    b_flat = b.float().reshape(b.shape[0], -1)

    a_norm = torch.linalg.vector_norm(a_flat, dim=1, keepdim=True).clamp_min(eps)
    b_norm = torch.linalg.vector_norm(b_flat, dim=1, keepdim=True).clamp_min(eps)
    a_unit = a_flat / a_norm
    b_unit = b_flat / b_norm

    dot = (a_unit * b_unit).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)

    t_value = float(t)
    t_tensor = torch.full_like(theta, t_value)
    denominator = sin_theta.clamp_min(eps)
    coefficient_a = torch.sin((1.0 - t_tensor) * theta) / denominator
    coefficient_b = torch.sin(t_tensor * theta) / denominator
    spherical_direction = coefficient_a * a_unit + coefficient_b * b_unit

    # Near parallel vectors use normalized linear interpolation. Near-antipodal
    # vectors need an orthogonal great-circle direction because the linear
    # midpoint can collapse to zero. A deterministic basis vector supplies one.
    linear_raw = (1.0 - t_tensor) * a_unit + t_tensor * b_unit
    linear_direction = torch.nn.functional.normalize(linear_raw, dim=1, eps=eps)
    basis_index = a_unit.abs().argmin(dim=1)
    basis = torch.nn.functional.one_hot(basis_index, num_classes=a_unit.shape[1]).to(a_unit.dtype)
    orthogonal = basis - (basis * a_unit).sum(dim=1, keepdim=True) * a_unit
    orthogonal = torch.nn.functional.normalize(orthogonal, dim=1, eps=eps)
    antipodal_direction = (
        torch.cos(torch.pi * t_tensor) * a_unit
        + torch.sin(torch.pi * t_tensor) * orthogonal
    )
    near_singular = sin_theta.abs() < 1e-4
    near_parallel = near_singular & (dot > 0.0)
    near_antipodal = near_singular & (dot <= 0.0)
    direction = torch.where(near_parallel, linear_direction, spherical_direction)
    direction = torch.where(near_antipodal, antipodal_direction, direction)
    direction = torch.nn.functional.normalize(direction, dim=1, eps=eps)

    radius = (1.0 - t_tensor) * a_norm + t_tensor * b_norm
    result = (direction * radius).reshape(original_shape)
    return result.to(dtype=a.dtype)


def make_interpolation_path(
    start: torch.Tensor,
    end: torch.Tensor,
    steps: int,
    *,
    method: str = "slerp",
) -> list[torch.Tensor]:
    """Create a path including both endpoints, with one tensor per position."""
    if steps < 2:
        raise ValueError("steps must be >= 2")
    if start.shape != end.shape:
        raise ValueError("start and end tensors must have identical shapes")
    if method not in {"linear", "slerp"}:
        raise ValueError("method must be 'linear' or 'slerp'")

    interpolate = spherical_interpolate if method == "slerp" else linear_interpolate
    path = []
    for index in range(steps):
        fraction = index / (steps - 1)
        if index == 0:
            path.append(start.clone())
        elif index == steps - 1:
            path.append(end.clone())
        else:
            path.append(interpolate(start, end, fraction))
    return path


def _validate_pair(a: torch.Tensor, b: torch.Tensor, t: float) -> None:
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("a and b must be torch.Tensor instances")
    if a.shape != b.shape:
        raise ValueError("a and b must have identical shapes")
    if not a.is_floating_point() or not b.is_floating_point():
        raise TypeError("a and b must be floating-point tensors")
    if a.device != b.device:
        raise ValueError("a and b must be on the same device")
    if not 0.0 <= float(t) <= 1.0:
        raise ValueError("t must be in [0, 1]")
