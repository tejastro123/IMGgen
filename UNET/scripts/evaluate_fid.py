"""Compute a TorchMetrics FID diagnostic against the CIFAR-10 test split.

Use feature=64 for an inexpensive exploratory run. For standard 2048-D Inception
FID, use feature=2048 and preferably >=5,000 samples; protocol details matter.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.common import (build_cifar_test_loader, images_01_to_uint8,
                          images_minus1_to_uint8, load_model_and_schedule,
                          resolve_device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--feature", type=int, choices=[64, 192, 768, 2048], default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default="outputs/lesson08_diagnostics/fid_result.json")
    args = parser.parse_args()
    if args.num_samples < 2 or args.batch_size < 1:
        parser.error("num-samples must be >=2 and batch-size must be positive")
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError as exc:
        raise SystemExit("Install optional dependencies: pip install -r optional_eval_requirements.txt") from exc

    device = resolve_device(args.device)
    model, schedule, checkpoint = load_model_and_schedule(
        args.checkpoint, args.project_root, device, args.weights
    )
    metric = FrechetInceptionDistance(feature=args.feature, normalize=False).to(device)
    # Accumulate covariance statistics in float64 for better numerical stability.
    metric.set_dtype(torch.float64)
    loader = build_cifar_test_loader(args.batch_size)
    seen = 0
    for real_images, _labels in loader:
        if seen >= args.num_samples:
            break
        take = min(real_images.shape[0], args.num_samples - seen)
        metric.update(images_01_to_uint8(real_images[:take].to(device)), real=True)
        seen += take
    if seen != args.num_samples:
        raise RuntimeError(f"CIFAR-10 test split provided only {seen} images")

    from src.imagegen.diffusion.sampler import sample_ddpm
    generator = torch.Generator(device=device).manual_seed(args.seed)
    produced = 0
    while produced < args.num_samples:
        current = min(args.batch_size, args.num_samples - produced)
        fake = sample_ddpm(model, schedule, (current, 3, 32, 32), device,
                           generator=generator)
        metric.update(images_minus1_to_uint8(fake), real=False)
        produced += current
        print(f"Generated/evaluated {produced}/{args.num_samples}")

    value = float(metric.compute().item())
    result = {
        "metric": "TorchMetrics FrechetInceptionDistance",
        "fid": value,
        "feature_dimension": args.feature,
        "num_real": seen,
        "num_generated": produced,
        "real_split": "CIFAR-10 test",
        "weights": args.weights,
        "checkpoint_step": checkpoint.get("optimizer_step"),
        "seed": args.seed,
        "device": str(device),
        "protocol_note": "Exploratory result; do not compare across feature dimensions, sample counts, or implementations.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
