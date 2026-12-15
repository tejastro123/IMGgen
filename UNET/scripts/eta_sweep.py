"""Compare DDIM stochasticity settings at a fixed inference-step budget."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

from _common import choose_device, load_model_and_schedule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imagegen_ddim import sample_ddim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--etas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "eta_sweep")
    args = parser.parse_args()

    if not 2 <= args.steps:
        parser.error("--steps must be >= 2")
    if any(not 0.0 <= eta <= 1.0 for eta in args.etas):
        parser.error("Every eta value must be in [0, 1]")
    if args.num_images < 1 or args.batch_size < 1:
        parser.error("--num-images and --batch-size must be positive")

    device = choose_device(args.device)
    model, schedule, _checkpoint = load_model_and_schedule(
        args.project_root.resolve(), args.checkpoint.resolve(), args.weights, device
    )
    if args.steps > schedule.timesteps:
        parser.error(f"--steps cannot exceed {schedule.timesteps}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for eta in args.etas:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        samples_list: list[torch.Tensor] = []
        remaining = args.num_images
        while remaining:
            current_batch = min(args.batch_size, remaining)
            samples = sample_ddim(
                model, schedule, (current_batch, 3, 32, 32), device,
                inference_steps=args.steps, eta=eta, generator=generator,
            )
            samples_list.append(samples.cpu())
            remaining -= current_batch
        images = torch.cat(samples_list, dim=0)
        output = args.output_dir / f"ddim_steps{args.steps}_eta{eta:g}.png"
        save_image(
            images, output, nrow=max(1, int(args.num_images ** 0.5)),
            normalize=True, value_range=(-1, 1),
        )
        print(f"Saved eta={eta:g}: {output}")


if __name__ == "__main__":
    main()
