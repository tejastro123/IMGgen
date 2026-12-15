"""Generate a CIFAR-sized grid using the Lesson 07 checkpoint and DDIM."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from _common import choose_device, load_model_and_schedule

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from imagegen_ddim import sample_ddim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True,
                        help="Path to extracted IMAGEGEN-AI-Lesson-07")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "ddim_samples.png")
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-clip", action="store_true")
    args = parser.parse_args()

    if args.num_images < 1 or args.batch_size < 1:
        parser.error("--num-images and --batch-size must be positive")
    device = choose_device(args.device)
    model, schedule, _checkpoint = load_model_and_schedule(
        args.project_root.resolve(), args.checkpoint.resolve(), args.weights, device
    )
    if args.steps > schedule.timesteps:
        parser.error(f"--steps cannot exceed training timesteps ({schedule.timesteps})")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    batches: list[torch.Tensor] = []
    remaining = args.num_images
    while remaining:
        batch = min(args.batch_size, remaining)
        samples = sample_ddim(
            model, schedule, (batch, 3, 32, 32), device,
            inference_steps=args.steps,
            eta=args.eta,
            clip_denoised=not args.no_clip,
            generator=generator,
        )
        batches.append(samples.cpu())
        remaining -= batch
        print(f"Generated {args.num_images - remaining}/{args.num_images}")

    images = torch.cat(batches, dim=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        images, args.output, nrow=max(1, int(args.num_images ** 0.5)),
        normalize=True, value_range=(-1, 1),
    )
    print(f"Saved {len(images)} images to {args.output}")
    print(f"Sampler=DDIM steps={args.steps} eta={args.eta} weights={args.weights} seed={args.seed}")


if __name__ == "__main__":
    main()
