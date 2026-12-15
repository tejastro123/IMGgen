"""Generate fixed-seed online/EMA grids from a Lesson 07 checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.common import load_model_and_schedule, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, help="Path to extracted Lesson 07 project")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=["online", "ema", "both"], default="both")
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", default="outputs/lesson08_samples")
    args = parser.parse_args()
    if args.num_images < 1 or args.batch_size < 1:
        parser.error("--num-images and --batch-size must be positive")

    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    from src.imagegen.diffusion.sampler import sample_ddpm

    weight_choices = ["online", "ema"] if args.weights == "both" else [args.weights]
    results = []
    for choice in weight_choices:
        model, schedule, checkpoint = load_model_and_schedule(
            args.checkpoint, args.project_root, device, choice
        )
        generator = torch.Generator(device=device).manual_seed(args.seed)
        batches = []
        remaining = args.num_images
        while remaining:
            current = min(args.batch_size, remaining)
            samples = sample_ddpm(
                model, schedule, (current, 3, 32, 32), device,
                generator=generator,
            )
            batches.append(samples.cpu())
            remaining -= current
        images = torch.cat(batches, dim=0)
        output_path = output_dir / f"{choice}_seed{args.seed}_step{checkpoint.get('optimizer_step', 'unknown')}.png"
        save_image(images, output_path, nrow=max(1, int(args.num_images ** 0.5)),
                   normalize=True, value_range=(-1, 1))
        results.append({
            "weights": choice,
            "checkpoint_step": checkpoint.get("optimizer_step"),
            "seed": args.seed,
            "num_images": args.num_images,
            "batch_size": args.batch_size,
            "device": str(device),
            "output": str(output_path),
        })
        print(f"Saved {choice} grid: {output_path}")

    metadata = output_dir / f"comparison_seed{args.seed}.json"
    metadata.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved comparison metadata: {metadata}")


if __name__ == "__main__":
    main()
