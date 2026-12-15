"""Compact multi-scale timestep-conditioned denoiser (U-Net-style prototype)."""
from __future__ import annotations

import torch
from torch import nn

from .blocks import (
    Downsample,
    SinusoidalTimeEmbedding,
    TimeConditionedResidualBlock,
    TimeMLP,
    UpsampleToSize,
)


class MultiScaleDenoiser(nn.Module):
    """A small two-skip encoder-decoder that predicts epsilon with shape-preserving output.

    The model is intentionally compact for CIFAR-10 experiments and 6 GB GPUs.
    It is U-Net-style, but is not claimed to reproduce the full DDPM/ADM architecture.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int | None = None,
        base_channels: int = 32,
        time_embedding_dim: int = 128,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(in_channels, base_channels, time_embedding_dim) < 1:
            raise ValueError("channel dimensions must be positive")
        out_channels = in_channels if out_channels is None else out_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        self.time_mlp = TimeMLP(time_embedding_dim, time_embedding_dim * 4)
        time_dim = time_embedding_dim * 4

        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.input_conv = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)

        self.enc0 = nn.ModuleList([
            TimeConditionedResidualBlock(c1, c1, time_dim, groups, dropout),
            TimeConditionedResidualBlock(c1, c1, time_dim, groups, dropout),
        ])
        self.down1 = Downsample(c1, c2)
        self.enc1 = nn.ModuleList([
            TimeConditionedResidualBlock(c2, c2, time_dim, groups, dropout),
            TimeConditionedResidualBlock(c2, c2, time_dim, groups, dropout),
        ])
        self.down2 = Downsample(c2, c3)
        self.bottleneck = nn.ModuleList([
            TimeConditionedResidualBlock(c3, c3, time_dim, groups, dropout),
            TimeConditionedResidualBlock(c3, c3, time_dim, groups, dropout),
        ])

        self.up1 = UpsampleToSize(c3, c2)
        self.dec1 = nn.ModuleList([
            TimeConditionedResidualBlock(c2 * 2, c2, time_dim, groups, dropout),
            TimeConditionedResidualBlock(c2, c2, time_dim, groups, dropout),
        ])
        self.up0 = UpsampleToSize(c2, c1)
        self.dec0 = nn.ModuleList([
            TimeConditionedResidualBlock(c1 * 2, c1, time_dim, groups, dropout),
            TimeConditionedResidualBlock(c1, c1, time_dim, groups, dropout),
        ])

        self.output_norm = nn.GroupNorm(groups if c1 % groups == 0 else 1, c1)
        self.output_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    @staticmethod
    def _run_blocks(
        x: torch.Tensor,
        blocks: nn.ModuleList,
        time_embedding: torch.Tensor,
    ) -> torch.Tensor:
        for block in blocks:
            x = block(x, time_embedding)
        return x

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,C,H,W], got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {x.shape[1]}")
        if timesteps.ndim != 1 or timesteps.shape[0] != x.shape[0]:
            raise ValueError("timesteps must have shape [B] matching the image batch")
        if min(x.shape[-2:]) < 4:
            raise ValueError("input height and width must both be at least 4")

        t = self.time_mlp(self.time_embedding(timesteps))
        x0 = self.input_conv(x)
        skip0 = self._run_blocks(x0, self.enc0, t)
        x1 = self.down1(skip0)
        skip1 = self._run_blocks(x1, self.enc1, t)
        x2 = self.down2(skip1)
        x2 = self._run_blocks(x2, self.bottleneck, t)

        x = self.up1(x2, skip1.shape[-2:])
        x = torch.cat((x, skip1), dim=1)
        x = self._run_blocks(x, self.dec1, t)

        x = self.up0(x, skip0.shape[-2:])
        x = torch.cat((x, skip0), dim=1)
        x = self._run_blocks(x, self.dec0, t)
        return self.output_conv(torch.nn.functional.silu(self.output_norm(x)))


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters without materializing gradients."""
    return sum(
        p.numel() for p in model.parameters()
        if (p.requires_grad or not trainable_only)
    )
