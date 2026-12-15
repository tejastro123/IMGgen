"""Time-conditioned residual convolution block used by the baseline denoiser."""
from __future__ import annotations

import torch
from torch import nn


def _valid_groups(channels: int, requested_groups: int) -> int:
    if requested_groups <= 0:
        raise ValueError("requested_groups must be positive")
    for groups in range(min(channels, requested_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class TimeConditionedResidualBlock(nn.Module):
    """Two-convolution residual block with additive timestep conditioning.

    The time vector is projected to the output channel dimension and broadcast
    over spatial locations after the first convolution. This keeps the feature
    map shape unchanged and makes the block compatible with small batches.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        dropout: float = 0.0,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels, time_dim) <= 0:
            raise ValueError("channel dimensions and time_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.norm1 = nn.GroupNorm(_valid_groups(in_channels, norm_groups), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_projection = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(_valid_groups(out_channels, norm_groups), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,C,H,W], got {tuple(x.shape)}")
        if time_embedding.ndim != 2 or time_embedding.shape[0] != x.shape[0]:
            raise ValueError("time_embedding must have shape [B,time_dim]")

        h = self.conv1(self.activation(self.norm1(x)))
        time_bias = self.time_projection(self.activation(time_embedding))
        h = h + time_bias[:, :, None, None]
        h = self.conv2(self.dropout(self.activation(self.norm2(h))))
        return self.shortcut(x) + h
