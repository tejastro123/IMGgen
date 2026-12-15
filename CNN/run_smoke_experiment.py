"""Run a reproducible synthetic-data shape/gradient smoke experiment."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from src.multiscale_denoiser import MultiScaleDenoiser, count_parameters
from src.process import make_beta_schedule, epsilon_mse_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    model = MultiScaleDenoiser(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    betas = make_beta_schedule(1000, "linear").to(device)

    losses = []
    model.train()
    for step in range(args.steps):
        x0 = torch.rand(args.batch_size, 3, args.image_size, args.image_size, device=device) * 2 - 1
        t = torch.randint(0, betas.numel(), (args.batch_size,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = epsilon_mse_loss(model, x0, t, betas)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    result = {
        "device": str(device),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "base_channels": args.base_channels,
        "trainable_parameters": count_parameters(model),
        "optimizer_steps": args.steps,
        "losses": losses,
        "cuda_peak_memory_mb": (
            round(torch.cuda.max_memory_allocated(device) / 1024**2, 2)
            if device.type == "cuda" else None
        ),
        "note": "Synthetic-data smoke test only; not a CIFAR-10 training result.",
    }
    out = ROOT / "outputs" / "smoke_experiment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
