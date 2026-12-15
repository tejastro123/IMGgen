"""Generate an image sequence by interpolating between two Gaussian noise seeds."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imagegen_ddim.interpolation import make_interpolation_path
from _common import choose_device, load_unconditional_model_and_schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson07-root", type=Path, required=True)
    parser.add_argument("--lesson09-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--method", choices=["linear", "slerp"], default="slerp")
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed-a", type=int, default=1234)
    parser.add_argument("--seed-b", type=int, default=5678)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "noise_interpolation.png")
    args = parser.parse_args()

    if args.steps < 2:
        parser.error("--steps must be >= 2")
    device = choose_device(args.device)
    model, schedule, _ = load_unconditional_model_and_schedule(
        args.lesson07_root, args.lesson09_root, args.checkpoint, args.weights, device
    )
    if args.ddim_steps > int(schedule.timesteps):
        parser.error("--ddim-steps cannot exceed the checkpoint training timestep count")

    from imagegen_ddim.sampler import sample_ddim

    generator_a = torch.Generator(device=device).manual_seed(args.seed_a)
    generator_b = torch.Generator(device=device).manual_seed(args.seed_b)
    start = torch.randn((1, 3, 32, 32), device=device, generator=generator_a)
    end = torch.randn((1, 3, 32, 32), device=device, generator=generator_b)
    path = make_interpolation_path(start, end, args.steps, method=args.method)

    generated = []
    for index, initial_noise in enumerate(path):
        sample = sample_ddim(
            model, schedule, (1, 3, 32, 32), device,
            inference_steps=args.ddim_steps,
            eta=0.0,
            generator=None,
            initial_noise=initial_noise,
        )
        generated.append(sample.cpu())
        print(f"Prepared interpolation frame {index + 1}/{len(path)}")

    grid = torch.cat(generated, dim=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, args.output, nrow=args.steps, normalize=True, value_range=(-1, 1))
    print(f"Saved {len(generated)} frames to {args.output}")
    print(f"method={args.method}, DDIM steps={args.ddim_steps}, eta=0, weights={args.weights}")


if __name__ == "__main__":
    main()
