"""Compare full DDPM sampling with several DDIM inference-step budgets."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from _common import choose_device, load_model_and_schedule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imagegen_ddim import sample_ddim


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--ddim-steps", type=int, nargs="+", default=[10, 20, 50, 100, 250])
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "sampler_benchmark")
    args = parser.parse_args()

    if args.num_images < 1 or args.batch_size < 1:
        parser.error("--num-images and --batch-size must be positive")
    if not args.ddim_steps or any(step < 2 for step in args.ddim_steps):
        parser.error("Every DDIM step count must be >= 2")

    device = choose_device(args.device)
    model, schedule, _checkpoint = load_model_and_schedule(
        args.project_root.resolve(), args.checkpoint.resolve(), args.weights, device
    )
    if any(step > schedule.timesteps for step in args.ddim_steps):
        parser.error(f"DDIM steps cannot exceed {schedule.timesteps}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    # Each sampler receives a generator with the same seed. Initial x_T is
    # therefore controlled across methods; stochastic DDPM/eta>0 trajectories
    # consume additional random numbers after initialization.
    methods: list[tuple[str, int | None]] = [("ddpm", schedule.timesteps)]
    methods.extend(("ddim", int(step)) for step in args.ddim_steps)

    for method, step_count in methods:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        generated: list[torch.Tensor] = []
        remaining = args.num_images
        synchronize(device)
        start = time.perf_counter()
        while remaining:
            current_batch = min(args.batch_size, remaining)
            shape = (current_batch, 3, 32, 32)
            if method == "ddpm":
                from imagegen.diffusion.sampler import sample_ddpm
                samples = sample_ddpm(
                    model, schedule, shape, device, generator=generator
                )
            else:
                samples = sample_ddim(
                    model, schedule, shape, device,
                    inference_steps=int(step_count), eta=args.eta,
                    generator=generator,
                )
            generated.append(samples.cpu())
            remaining -= current_batch
        synchronize(device)
        elapsed = time.perf_counter() - start

        images = torch.cat(generated, dim=0)
        image_name = f"{method}_{step_count}_steps.png"
        save_image(
            images, args.output_dir / image_name,
            nrow=max(1, int(args.num_images ** 0.5)),
            normalize=True, value_range=(-1, 1),
        )
        record = {
            "sampler": method,
            "steps": int(step_count),
            "eta": args.eta if method == "ddim" else "ddpm_native",
            "weights": args.weights,
            "seed": args.seed,
            "num_images": args.num_images,
            "batch_size": args.batch_size,
            "elapsed_seconds": f"{elapsed:.6f}",
            "seconds_per_image": f"{elapsed / args.num_images:.6f}",
            "images_file": image_name,
            "device": str(device),
        }
        records.append(record)
        print(
            f"{method.upper():4s} steps={step_count:4d} "
            f"elapsed={elapsed:.3f}s ({elapsed / args.num_images:.3f}s/image)"
        )

    csv_path = args.output_dir / "sampler_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved benchmark table: {csv_path}")


if __name__ == "__main__":
    main()
