"""Generate a class grid using configurable classifier-free guidance."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from _common import (
    CIFAR10_NAMES,
    choose_device,
    generate_in_chunks,
    load_conditional_model_and_schedule,
    make_initial_noise,
    save_grid,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson07-root", type=Path, required=True)
    parser.add_argument("--lesson10-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--guidance-rescale", type=float, default=0.0)
    parser.add_argument("--batch-mode", choices=["sequential", "concatenated"], default="sequential")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "cfg_samples.png")
    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if not args.classes:
        parser.error("At least one class is required")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    device = choose_device(args.device)
    model, schedule, num_classes, _ = load_conditional_model_and_schedule(
        lesson07_root=args.lesson07_root,
        lesson10_root=args.lesson10_root,
        lesson11_root=ROOT,
        checkpoint_path=args.checkpoint,
        weights=args.weights,
        device=device,
    )
    if any(label < 0 or label >= num_classes for label in args.classes):
        parser.error(f"--classes must be in [0, {num_classes - 1}]")

    requested = [label for _ in range(args.repeat) for label in args.classes]
    labels = torch.tensor(requested, dtype=torch.long, device=device)
    initial_noise = make_initial_noise(
        len(requested), image_shape=(3, 32, 32), device=device, seed=args.seed
    )
    samples = generate_in_chunks(
        model, schedule, labels, initial_noise,
        num_classes=num_classes,
        batch_size=args.batch_size,
        inference_steps=args.steps,
        eta=args.eta,
        guidance_scale=args.guidance_scale,
        guidance_rescale=args.guidance_rescale,
        batch_mode=args.batch_mode,
        seed=args.seed,
    )
    save_grid(samples, args.output, nrow=len(args.classes))
    class_names = [CIFAR10_NAMES[label] if label < len(CIFAR10_NAMES) else str(label) for label in args.classes]
    print(f"Saved {len(samples)} images to {args.output}")
    print(
        f"weights={args.weights} classes={class_names} steps={args.steps} "
        f"eta={args.eta} guidance={args.guidance_scale} "
        f"guidance_rescale={args.guidance_rescale} seed={args.seed}"
    )


if __name__ == "__main__":
    main()
