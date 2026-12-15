"""Run one end-to-end forward/backward update on synthetic CIFAR-shaped tensors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from src.denoiser import TimeConditionedDenoiser
from src.schedule import LinearNoiseSchedule
from src.objective import epsilon_prediction_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(1234)

    model = TimeConditionedDenoiser(
        in_channels=3, base_channels=64, num_res_blocks=4,
        num_timesteps=1000, dropout=0.0,
    ).to(device)
    schedule = LinearNoiseSchedule(num_timesteps=1000).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    x0 = torch.rand(args.batch_size, 3, args.image_size, args.image_size, device=device) * 2 - 1

    losses = []
    model.train()
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = epsilon_prediction_loss(model, x0, schedule)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    output = {
        "device": str(device),
        "batch_size": args.batch_size,
        "image_shape": [3, args.image_size, args.image_size],
        "num_timesteps": schedule.num_timesteps,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "steps": args.steps,
        "losses": losses,
        "finite_loss": all(torch.isfinite(torch.tensor(v)).item() for v in losses),
    }
    out_path = ROOT / "outputs" / "smoke_test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
