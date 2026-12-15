"""Generate standard Gaussian samples and report empirical diagnostics."""

from __future__ import annotations

import argparse

import torch


def sample_standard_normal(
    num_samples: int,
    seed: int = 42,
    device: str = "cpu",
) -> torch.Tensor:
    """Return reproducible samples from N(0, I)."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(num_samples, generator=generator, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    values = sample_standard_normal(args.samples, args.seed, args.device)
    print(f"Device: {values.device}")
    print(f"Samples: {values.numel():,}")
    print(f"Empirical mean: {values.mean().item():.6f}")
    print(f"Empirical standard deviation: {values.std(unbiased=True).item():.6f}")
    print(f"Empirical variance: {values.var(unbiased=True).item():.6f}")


if __name__ == "__main__":
    main()
