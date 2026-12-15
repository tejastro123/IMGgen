"""Profile model widths for parameter count, inference latency, and peak CUDA memory."""
from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from src.multiscale_denoiser import MultiScaleDenoiser, count_parameters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    rows = []
    for width in args.widths:
        model = MultiScaleDenoiser(base_channels=width).to(device).eval()
        x = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
        t = torch.randint(0, 1000, (args.batch_size,), device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(2):
                _ = model(x, t)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(args.repeats):
                _ = model(x, t)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter() - start) * 1000 / args.repeats
        peak_mb = round(torch.cuda.max_memory_allocated(device) / 1024**2, 2) if device.type == "cuda" else ""
        rows.append({"base_channels": width, "parameters": count_parameters(model), "batch_size": args.batch_size,
                     "image_size": args.image_size, "device": str(device), "mean_forward_ms": round(latency_ms, 3),
                     "peak_cuda_allocated_mb": peak_mb})
        del model, x, t
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out = ROOT / "outputs" / "architecture_profile.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
