"""Time-step embeddings for discrete diffusion models."""
from __future__ import annotations

import math
import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding of integer diffusion indices.

    The input index is zero-based in code: t=0 denotes the first noising
    transition (paper notation x_1), while x_0 is the clean image.
    """

    def __init__(self, embedding_dim: int, max_period: int = 10_000) -> None:
        super().__init__()
        if embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2")
        self.embedding_dim = int(embedding_dim)
        self.max_period = int(max_period)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim != 1:
            raise ValueError(f"timesteps must have shape [B], got {tuple(timesteps.shape)}")
        half = self.embedding_dim // 2
        device = timesteps.device
        # Frequencies span [1, 1/max_period], as in common diffusion U-Nets.
        exponent = -math.log(self.max_period) * torch.arange(
            half, device=device, dtype=torch.float32
        ) / max(half - 1, 1)
        frequencies = torch.exp(exponent)
        args = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embedding_dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding
