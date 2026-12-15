"""Compact timestep-conditioned CNN that predicts DDPM noise."""
from __future__ import annotations

import torch
from torch import nn

from src.residual_block import TimeConditionedResidualBlock
from src.time_embedding import TimeEmbeddingMLP


class TimeConditionedDenoiser(nn.Module):
    """Predict epsilon from a noisy image x_t and its integer timestep t.

    This is a deliberately compact constant-resolution residual CNN baseline,
    not a full U-Net. It preserves the input spatial dimensions and is intended
    for CIFAR-10-sized experiments before introducing multiscale U-Net blocks.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int | None = None,
        base_channels: int = 64,
        num_res_blocks: int = 4,
        time_embedding_dim: int = 128,
        time_hidden_dim: int = 256,
        num_timesteps: int = 1000,
        dropout: float = 0.0,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        if min(in_channels, out_channels, base_channels, num_res_blocks, num_timesteps) <= 0:
            raise ValueError("channel counts, block count and num_timesteps must be positive")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.num_timesteps = int(num_timesteps)

        self.time_embedding = TimeEmbeddingMLP(
            embedding_dim=time_embedding_dim,
            hidden_dim=time_hidden_dim,
        )
        self.input_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.res_blocks = nn.ModuleList([
            TimeConditionedResidualBlock(
                in_channels=base_channels,
                out_channels=base_channels,
                time_dim=time_hidden_dim,
                dropout=dropout,
                norm_groups=norm_groups,
            )
            for _ in range(num_res_blocks)
        ])
        groups = min(norm_groups, base_channels)
        while base_channels % groups != 0:
            groups -= 1
        self.output_norm = nn.GroupNorm(groups, base_channels)
        self.output_activation = nn.SiLU()
        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if x_t.ndim != 4:
            raise ValueError(f"x_t must have shape [B,C,H,W], got {tuple(x_t.shape)}")
        if x_t.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {x_t.shape[1]}")
        if timesteps.ndim != 1 or timesteps.shape[0] != x_t.shape[0]:
            raise ValueError("timesteps must have shape [batch]")
        if timesteps.numel() and (torch.any(timesteps < 0) or torch.any(timesteps >= self.num_timesteps)):
            raise ValueError(f"timesteps must be in [0, {self.num_timesteps - 1}]")

        t_emb = self.time_embedding(timesteps)
        h = self.input_conv(x_t)
        for block in self.res_blocks:
            h = block(h, t_emb)
        return self.output_conv(self.output_activation(self.output_norm(h)))
