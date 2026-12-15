"""Generate an unconditional CIFAR-sized image grid from a training checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import yaml
from torchvision.utils import save_image

from imagegen.diffusion import DDPMSchedule, sample_ddpm
from imagegen.models import DiffusionUNet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "samples" / "ema_samples.png"))
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--weights", choices=["ema", "online"], default="ema",
                        help="Choose EMA (default) or current online model weights")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = DiffusionUNet(**config["model"]).to(device)
    if args.weights == "ema":
        if "ema" not in checkpoint:
            raise KeyError("Checkpoint has no EMA weights; use --weights online")
        model.load_state_dict(checkpoint["ema"]["model"])
        print("Loaded EMA weights")
    else:
        model.load_state_dict(checkpoint["model"])
        print("Loaded online model weights")
    model.eval()

    diffusion_cfg = config["diffusion"]
    schedule = DDPMSchedule(
        timesteps=int(diffusion_cfg["timesteps"]),
        beta_start=float(diffusion_cfg["beta_start"]),
        beta_end=float(diffusion_cfg["beta_end"]),
        schedule=str(diffusion_cfg.get("schedule", "linear")),
    ).to(device)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    generated = []
    remaining = args.num_images
    while remaining > 0:
        current_batch = min(args.batch_size, remaining)
        samples = sample_ddpm(
            model, schedule, (current_batch, 3, 32, 32), device,
            generator=generator,
        )
        generated.append(samples.cpu())
        remaining -= current_batch
        print(f"Generated {args.num_images - remaining}/{args.num_images}")

    images = torch.cat(generated, dim=0)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(images, output_path, nrow=max(1, int(args.num_images ** 0.5)), normalize=True, value_range=(-1, 1))
    print(f"Saved {len(images)} generated images to {output_path}")


if __name__ == "__main__":
    main()
