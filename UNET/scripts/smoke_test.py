"""Run a CPU/GPU forward, loss, backward, and optimizer smoke test."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from imagegen.models import DiffusionUNet
from imagegen.diffusion import DDPMSchedule
from imagegen.training import ddpm_epsilon_loss
from imagegen.models.unet import count_parameters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=32)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    model = DiffusionUNet(
        in_channels=3, base_channels=args.base_channels,
        channel_mults=(1, 2, 4), num_res_blocks=2,
        attention_levels=(1, 2), num_heads=4,
    ).to(device)
    schedule = DDPMSchedule(timesteps=1000, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    images = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = ddpm_epsilon_loss(model, images, schedule)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    print(f"device={device}")
    print(f"parameters={count_parameters(model):,}")
    print(f"input_shape={tuple(images.shape)}")
    print(f"output_shape={tuple(model(images, torch.zeros(args.batch_size, dtype=torch.long, device=device)).shape)}")
    print(f"loss={loss.item():.6f}")
    if device.type == "cuda":
        print(f"peak_cuda_memory_mb={torch.cuda.max_memory_allocated(device) / 1024**2:.1f}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
