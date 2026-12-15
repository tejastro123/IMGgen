"""Sinusoidal diffusion-timestep embeddings and their learned projection."""
from __future__ import annotations

import math
import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Map scalar integer timesteps to fixed sinusoidal feature vectors.

    Parameters
    ----------
    embedding_dim:
        Output feature dimension. Odd dimensions are supported by appending
        one zero feature.
    max_period:
        Controls the longest sinusoidal period, following the common
        Transformer/DDPM positional-embedding construction.
    """

    def __init__(self, embedding_dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if max_period <= 0:
            raise ValueError("max_period must be positive")
        self.embedding_dim = int(embedding_dim)
        self.max_period = float(max_period)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim != 1:
            raise ValueError(
                f"timesteps must have shape [batch], got {tuple(timesteps.shape)}"
            )
        t = timesteps.to(dtype=torch.float32)
        half = self.embedding_dim // 2
        if half == 0:
            return t[:, None]
        denominator = max(half, 1)
        frequencies = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / denominator
        )
        angles = t[:, None] * frequencies[None, :]
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.embedding_dim % 2:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return embedding


class TimeEmbeddingMLP(nn.Module):
    """Sinusoidal embedding followed by a trainable nonlinear projection."""

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        max_period: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.sinusoidal = SinusoidalTimeEmbedding(embedding_dim, max_period)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_dim = hidden_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal(timesteps))
