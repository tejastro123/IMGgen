"""A compact, time-conditioned DDPM U-Net for 32x32 research experiments."""
from __future__ import annotations

from collections.abc import Sequence
import torch
from torch import nn

from .blocks import Downsample, ResidualBlock, SelfAttention2d, Upsample
from .embeddings import SinusoidalTimeEmbedding


class DownStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int,
                 num_res_blocks: int, use_attention: bool, num_heads: int,
                 dropout: float) -> None:
        super().__init__()
        blocks, attentions = [], []
        current = in_channels
        for _ in range(num_res_blocks):
            blocks.append(ResidualBlock(current, out_channels, time_dim, dropout))
            attentions.append(SelfAttention2d(out_channels, num_heads) if use_attention else nn.Identity())
            current = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.attentions = nn.ModuleList(attentions)

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skips = []
        for block, attention in zip(self.blocks, self.attentions):
            x = block(x, time_embedding)
            x = attention(x)
            skips.append(x)
        return x, skips


class UpStage(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int,
                 time_dim: int, num_res_blocks: int, use_attention: bool,
                 num_heads: int, dropout: float) -> None:
        super().__init__()
        blocks, attentions = [], []
        current = in_channels + skip_channels
        for _ in range(num_res_blocks):
            blocks.append(ResidualBlock(current, out_channels, time_dim, dropout))
            attentions.append(SelfAttention2d(out_channels, num_heads) if use_attention else nn.Identity())
            current = out_channels + skip_channels
        self.blocks = nn.ModuleList(blocks)
        self.attentions = nn.ModuleList(attentions)

    def forward(self, x: torch.Tensor, skip_features: list[torch.Tensor],
                time_embedding: torch.Tensor) -> torch.Tensor:
        for block, attention in zip(self.blocks, self.attentions):
            if not skip_features:
                raise RuntimeError("U-Net skip stack underflow")
            skip = skip_features.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                raise RuntimeError(
                    f"Skip spatial mismatch: decoder {tuple(x.shape[-2:])}, "
                    f"encoder {tuple(skip.shape[-2:])}"
                )
            x = torch.cat([x, skip], dim=1)
            x = block(x, time_embedding)
            x = attention(x)
        return x


class DiffusionUNet(nn.Module):
    """DDPM epsilon-predictor with a contracting path, bottleneck, and expanding path.

    Parameters are intentionally exposed so architecture ablations can be run
    without modifying the implementation.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4),
        num_res_blocks: int = 2,
        attention_levels: Sequence[int] = (1, 2),
        num_heads: int = 4,
        dropout: float = 0.0,
        time_dim: int | None = None,
    ) -> None:
        super().__init__()
        if in_channels < 1 or base_channels < 4:
            raise ValueError("in_channels must be positive and base_channels >= 4")
        if not channel_mults or any(mult < 1 for mult in channel_mults):
            raise ValueError("channel_mults must be a non-empty sequence of positive integers")
        if num_res_blocks < 1:
            raise ValueError("num_res_blocks must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.channel_mults = tuple(int(m) for m in channel_mults)
        self.num_res_blocks = num_res_blocks
        self.attention_levels = tuple(int(i) for i in attention_levels)
        self.time_dim = int(time_dim or base_channels * 4)

        self.time_embedding = SinusoidalTimeEmbedding(self.time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim * 4),
            nn.SiLU(),
            nn.Linear(self.time_dim * 4, self.time_dim),
        )

        channel_levels = [base_channels * mult for mult in self.channel_mults]
        self.stem = nn.Conv2d(in_channels, channel_levels[0], kernel_size=3, padding=1)

        self.down_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current_channels = channel_levels[0]
        for level, level_channels in enumerate(channel_levels):
            self.down_stages.append(
                DownStage(
                    current_channels, level_channels, self.time_dim, num_res_blocks,
                    level in self.attention_levels, num_heads, dropout,
                )
            )
            current_channels = level_channels
            if level < len(channel_levels) - 1:
                next_channels = channel_levels[level + 1]
                self.downsamples.append(Downsample(current_channels, next_channels))
                current_channels = next_channels

        self.middle1 = ResidualBlock(current_channels, current_channels, self.time_dim, dropout)
        self.middle_attention = SelfAttention2d(current_channels, num_heads)
        self.middle2 = ResidualBlock(current_channels, current_channels, self.time_dim, dropout)

        self.up_stages = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in reversed(range(len(channel_levels))):
            level_channels = channel_levels[level]
            self.up_stages.append(
                UpStage(
                    current_channels, level_channels, level_channels, self.time_dim,
                    num_res_blocks, level in self.attention_levels, num_heads, dropout,
                )
            )
            current_channels = level_channels
            if level > 0:
                previous_channels = channel_levels[level - 1]
                self.upsamples.append(Upsample(current_channels, previous_channels))
                current_channels = previous_channels

        self.output_norm = nn.GroupNorm(
            min(8, current_channels) if current_channels % min(8, current_channels) == 0 else 1,
            current_channels,
        )
        self.output_activation = nn.SiLU()
        self.output_conv = nn.Conv2d(current_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,C,H,W], got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        if timesteps.ndim != 1 or timesteps.shape[0] != x.shape[0]:
            raise ValueError("timesteps must have shape [B] matching the image batch")
        if len(self.channel_mults) > 1:
            divisor = 2 ** (len(self.channel_mults) - 1)
            if x.shape[-2] % divisor or x.shape[-1] % divisor:
                raise ValueError(
                    f"Input height and width must be divisible by {divisor}; "
                    f"got {tuple(x.shape[-2:])}"
                )

        time_embedding = self.time_mlp(self.time_embedding(timesteps))
        x = self.stem(x)
        skip_features: list[torch.Tensor] = []

        for level, stage in enumerate(self.down_stages):
            x, stage_skips = stage(x, time_embedding)
            skip_features.extend(stage_skips)
            if level < len(self.downsamples):
                x = self.downsamples[level](x)

        x = self.middle1(x, time_embedding)
        x = self.middle_attention(x)
        x = self.middle2(x, time_embedding)

        for stage_index, stage in enumerate(self.up_stages):
            x = stage(x, skip_features, time_embedding)
            if stage_index < len(self.upsamples):
                if not skip_features:
                    raise RuntimeError("Cannot infer upsample target: skip stack is empty")
                target_size = skip_features[-1].shape[-2:]
                x = self.upsamples[stage_index](x, target_size)

        if skip_features:
            raise RuntimeError(f"U-Net left {len(skip_features)} unused skip tensors")
        return self.output_conv(self.output_activation(self.output_norm(x)))


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters, optionally only those requiring gradients."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )
