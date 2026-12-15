"""Compare CFG scales using identical initial noise and labels."""
from __future__ import annotations

import argparse
import csv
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
    parser.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guidance-rescale", type=float, default=0.0)
    parser.add_argument("--batch-mode", choices=["sequential", "concatenated"], default="sequential")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "cfg_scale_sweep")
    args = parser.parse_args()

    if not args.classes or args.batch_size < 1:
        parser.error("Provide classes and a positive batch size")
    if not args.scales or any(scale < 0 for scale in args.scales):
        parser.error("All guidance scales must be non-negative")
    if len(set(args.scales)) != len(args.scales):
        parser.error("Guidance scales must be unique")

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

    labels = torch.tensor(args.classes, dtype=torch.long, device=device)
    initial_noise = make_initial_noise(
        len(args.classes), image_shape=(3, 32, 32), device=device, seed=args.seed
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "sweep_manifest.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "guidance_scale", "guidance_rescale", "weights", "steps", "eta",
            "seed", "classes", "output_file",
        ])
        for scale in args.scales:
            samples = generate_in_chunks(
                model, schedule, labels, initial_noise,
                num_classes=num_classes,
                batch_size=args.batch_size,
                inference_steps=args.steps,
                eta=args.eta,
                guidance_scale=scale,
                guidance_rescale=args.guidance_rescale,
                batch_mode=args.batch_mode,
                seed=args.seed,
            )
            output = output_dir / f"cfg_scale_{scale:g}.png"
            save_grid(samples, output, nrow=len(args.classes))
            class_names = ";".join(
                CIFAR10_NAMES[label] if label < len(CIFAR10_NAMES) else str(label)
                for label in args.classes
            )
            writer.writerow([
                scale, args.guidance_rescale, args.weights, args.steps,
                args.eta, args.seed, class_names, output.name,
            ])
            file.flush()
            print(f"Saved guidance scale {scale:g}: {output}")

    print(f"Sweep manifest: {summary_path}")


if __name__ == "__main__":
    main()
