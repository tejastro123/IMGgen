"""Reusable convolutional blocks for a small diffusion U-Net prototype."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def _valid_group_count(channels: int, requested_groups: int) -> int:
    """Choose the largest divisor of channels not exceeding requested_groups."""
    if channels < 1 or requested_groups < 1:
        raise ValueError("channels and requested_groups must be positive")
    for groups in range(min(channels, requested_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Map integer diffusion steps [B] to continuous sinusoidal embeddings [B, D]."""

    def __init__(self, dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()
        if dim < 2:
            raise ValueError("dim must be at least 2")
        self.dim = dim
        self.max_period = float(max_period)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim != 1:
            raise ValueError(f"timesteps must have shape [B], got {tuple(timesteps.shape)}")
        half = self.dim // 2
        device = timesteps.device
        # Compute in float32 for stable phase construction, even under autocast.
        steps = timesteps.float()
        exponent = -math.log(self.max_period) * torch.arange(
            half, device=device, dtype=torch.float32
        ) / max(half - 1, 1)
        frequencies = torch.exp(exponent)
        phases = steps[:, None] * frequencies[None, :]
        embedding = torch.cat((torch.sin(phases), torch.cos(phases)), dim=-1)
        if self.dim % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class TimeMLP(nn.Module):
    """Project sinusoidal embeddings into the shared residual-block condition space."""

    def __init__(self, embedding_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.net(embedding)


class TimeConditionedResidualBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm, SiLU, and additive time conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.norm1 = nn.GroupNorm(_valid_group_count(in_channels, groups), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_projection = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(_valid_group_count(out_channels, groups), out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        time_bias = self.time_projection(F.silu(time_embedding))[:, :, None, None]
        h = h + time_bias
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return F.silu(h + self.skip(x))


class Downsample(nn.Module):
    """Learned 3x3 stride-2 convolution; spatial dimensions become ceil(H/2), ceil(W/2)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UpsampleToSize(nn.Module):
    """Resize to the exact skip size, then learn a 3x3 channel-mixing convolution."""

    def __init__(self, in_channels: int, out_channels: int, mode: str = "bilinear") -> None:
        super().__init__()
        if mode not in {"bilinear", "nearest"}:
            raise ValueError("mode must be 'bilinear' or 'nearest'")
        self.mode = mode
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        kwargs = {"align_corners": False} if self.mode == "bilinear" else {}
        x = F.interpolate(x, size=target_size, mode=self.mode, **kwargs)
        return self.conv(x)
