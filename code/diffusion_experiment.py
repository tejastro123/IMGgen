"""Visualize direct forward diffusion on one CIFAR-10 image."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms

from noise_scheduler import NoiseScheduleConfig, NoiseScheduler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="linear")
    parser.add_argument("--image-index", type=int, default=0)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/forward_diffusion.png"))
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if args.image_index < 0:
        raise ValueError("image-index must be non-negative")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    dataset = datasets.CIFAR10(
        root=str(args.data_root), train=True, download=True, transform=transform
    )
    if args.image_index >= len(dataset):
        raise IndexError(f"image-index must be below {len(dataset)}")

    image, label = dataset[args.image_index]
    x0 = image.unsqueeze(0).to(device)
    scheduler = NoiseScheduler(
        NoiseScheduleConfig(num_steps=args.timesteps, schedule_type=args.schedule),
        device=device,
    )

    # These code indices map to paper timesteps index+1. Keep the final index valid.
    candidate_indices = [0, 99, 299, 599, args.timesteps - 1]
    indices = sorted({min(max(i, 0), args.timesteps - 1) for i in candidate_indices})

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    fixed_noise = torch.randn(x0.shape, device=device, generator=generator)

    columns = len(indices) + 1
    fig, axes = plt.subplots(1, columns, figsize=(3.0 * columns, 3.5))
    clean = ((x0[0].detach().cpu().permute(1, 2, 0) + 1.0) / 2.0).clamp(0, 1)
    axes[0].imshow(clean.numpy())
    axes[0].set_title(f"Clean x₀\nlabel={label}")
    axes[0].axis("off")

    for axis, index in zip(axes[1:], indices):
        timestep = torch.tensor([index], dtype=torch.long, device=device)
        xt, _ = scheduler.q_sample(x0, timestep, noise=fixed_noise)
        display = ((xt[0].detach().cpu().permute(1, 2, 0) + 1.0) / 2.0).clamp(0, 1)
        axis.imshow(display.numpy())
        axis.set_title(f"code index={index}\npaper t={index + 1}")
        axis.axis("off")

    fig.suptitle(f"Forward diffusion — {args.schedule} schedule, T={args.timesteps}")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"Device: {device}")
    print(f"CIFAR-10 index: {args.image_index}; class label: {label}")
    print(f"Saved visualization to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
