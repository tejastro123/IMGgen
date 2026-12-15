"""Smoke-test the DDPM epsilon objective with a tiny timestep-conditioned CNN.

By default, this uses synthetic tensors only to verify the training path.
Pass --dataset cifar10 to run a small real-data demonstration. This compact
CNN is an objective-integration example, not the project's final U-Net.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from diffusion_objective import DiffusionSchedule, epsilon_prediction_loss


class TinyNoisePredictor(nn.Module):
    """Small timestep-conditioned CNN used only for an integration smoke test."""

    def __init__(self, image_channels: int = 3, hidden_channels: int = 32, timesteps: int = 1000):
        super().__init__()
        self.time_embedding = nn.Embedding(timesteps, hidden_channels)
        self.conv_in = nn.Conv2d(image_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv_mid = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv_out = nn.Conv2d(hidden_channels, image_channels, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x_t)
        time = self.time_embedding(t).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(h + time)
        h = F.silu(self.conv_mid(h))
        return self.conv_out(h)


def build_loader(dataset_name: str, batch_size: int, num_workers: int) -> DataLoader:
    if dataset_name == "synthetic":
        # Synthetic input is for code-path validation, not meaningful learning.
        images = torch.rand(256, 3, 32, 32) * 2.0 - 1.0
        return DataLoader(TensorDataset(images), batch_size=batch_size, shuffle=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synthetic", "cifar10"], default="synthetic")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=str, default="outputs/objective_smoke_test.pt")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch-size must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schedule = DiffusionSchedule.linear(args.timesteps).to(device)
    model = TinyNoisePredictor(timesteps=args.timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loader = build_loader(args.dataset, args.batch_size, args.num_workers)
    iterator = iter(loader)

    model.train()
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        x0 = batch[0].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        loss = epsilon_prediction_loss(model, x0, schedule)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        print(f"step={step:04d} loss={loss.item():.6f} device={device}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "timesteps": args.timesteps,
            "dataset_mode": args.dataset,
            "steps": args.steps,
        },
        output_path,
    )
    print(f"Saved smoke-test checkpoint: {output_path.resolve()}")
    print("Note: this is an objective integration demo, not a trained image generator.")


if __name__ == "__main__":
    main()
