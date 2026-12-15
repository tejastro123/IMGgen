"""Feature-space precision/recall utilities for generative-model evaluation."""
from __future__ import annotations

import torch


def _kth_neighbor_radii(features: torch.Tensor, k: int, chunk_size: int) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError("features must have shape [N, D]")
    n = features.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must satisfy 1 <= k < N (got k={k}, N={n})")
    radii = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        distances = torch.cdist(features[start:end], features)
        row_indices = torch.arange(end - start, device=features.device)
        col_indices = torch.arange(start, end, device=features.device)
        distances[row_indices, col_indices] = torch.inf
        kth = distances.topk(k, dim=1, largest=False).values[:, -1]
        radii.append(kth)
    return torch.cat(radii, dim=0)


def _fraction_covered(query: torch.Tensor, manifold: torch.Tensor,
                      radii: torch.Tensor, chunk_size: int) -> torch.Tensor:
    covered_count = 0
    for start in range(0, query.shape[0], chunk_size):
        query_chunk = query[start:start + chunk_size]
        distances = torch.cdist(query_chunk, manifold)
        covered = (distances <= radii.unsqueeze(0)).any(dim=1)
        covered_count += int(covered.sum().item())
    return torch.tensor(covered_count / query.shape[0], dtype=torch.float64)


def knn_precision_recall(
    real_features: torch.Tensor,
    generated_features: torch.Tensor,
    *,
    k: int = 3,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Estimate k-NN manifold precision and recall.

    Precision: fraction of generated features covered by the real manifold.
    Recall: fraction of real features covered by the generated manifold.

    Features are expected to be finite floating-point matrices [N, D], already
    extracted using the same frozen feature network and preprocessing pipeline.
    """
    if real_features.ndim != 2 or generated_features.ndim != 2:
        raise ValueError("real_features and generated_features must be matrices")
    if real_features.shape[1] != generated_features.shape[1]:
        raise ValueError("real and generated feature dimensions must match")
    if real_features.shape[0] <= k or generated_features.shape[0] <= k:
        raise ValueError("each feature set must contain more than k samples")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    device = real_features.device
    generated_features = generated_features.to(device)
    real_features = real_features.float()
    generated_features = generated_features.float()
    if not torch.isfinite(real_features).all() or not torch.isfinite(generated_features).all():
        raise ValueError("features contain NaN or infinity")

    real_radii = _kth_neighbor_radii(real_features, k, chunk_size)
    generated_radii = _kth_neighbor_radii(generated_features, k, chunk_size)
    precision = _fraction_covered(generated_features, real_features, real_radii, chunk_size)
    recall = _fraction_covered(real_features, generated_features, generated_radii, chunk_size)
    return float(precision.item()), float(recall.item())
