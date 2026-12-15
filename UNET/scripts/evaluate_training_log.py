"""Plot and summarize IMAGEGEN-D1 training_log.csv."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"optimizer_step", "loss"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"CSV must contain columns {sorted(required)} and at least one row")
    parsed = []
    for row in rows:
        try:
            parsed_row = {key: float(value) for key, value in row.items()
                          if value not in (None, "")}
            if not math.isfinite(parsed_row["loss"]):
                continue
            parsed.append(parsed_row)
        except (TypeError, ValueError, KeyError):
            continue
    if not parsed:
        raise ValueError("No valid numeric rows found in training log")
    parsed.sort(key=lambda row: row["optimizer_step"])
    return parsed


def summarize(rows: list[dict], window: int) -> dict:
    losses = [r["loss"] for r in rows]
    tail_n = min(window, len(losses))
    head_n = min(window, len(losses))
    summary = {
        "rows": len(rows),
        "first_step": int(rows[0]["optimizer_step"]),
        "last_step": int(rows[-1]["optimizer_step"]),
        "first_window_size": head_n,
        "last_window_size": tail_n,
        "first_window_mean_loss": sum(losses[:head_n]) / head_n,
        "last_window_mean_loss": sum(losses[-tail_n:]) / tail_n,
        "minimum_loss": min(losses),
        "maximum_loss": max(losses),
        "non_finite_loss_rows_removed": 0,
    }
    if "grad_norm" in rows[0]:
        vals = [r["grad_norm"] for r in rows if "grad_norm" in r and math.isfinite(r["grad_norm"])]
        if vals:
            summary["mean_grad_norm"] = sum(vals) / len(vals)
            summary["last_grad_norm"] = vals[-1]
    if "learning_rate" in rows[0]:
        vals = [r["learning_rate"] for r in rows if "learning_rate" in r]
        if vals:
            summary["first_learning_rate"] = vals[0]
            summary["last_learning_rate"] = vals[-1]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--output-dir", default="outputs/lesson08_diagnostics")
    parser.add_argument("--window", type=int, default=100)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    rows = read_rows(Path(args.log))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps = [r["optimizer_step"] for r in rows]
    losses = [r["loss"] for r in rows]
    rolling = []
    for i in range(len(losses)):
        left = max(0, i - args.window + 1)
        rolling.append(sum(losses[left:i + 1]) / (i - left + 1))

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(steps, losses, alpha=0.30, label="Raw loss")
    axes[0].plot(steps, rolling, label=f"Rolling mean ({args.window})")
    axes[0].set_ylabel("MSE loss")
    axes[0].legend()
    if all("grad_norm" in row for row in rows):
        axes[1].plot(steps, [r["grad_norm"] for r in rows])
        axes[1].set_ylabel("Gradient norm")
    else:
        axes[1].text(0.5, 0.5, "grad_norm column unavailable", ha="center", va="center")
    if all("learning_rate" in row for row in rows):
        axes[2].plot(steps, [r["learning_rate"] for r in rows])
        axes[2].set_ylabel("Learning rate")
    else:
        axes[2].text(0.5, 0.5, "learning_rate column unavailable", ha="center", va="center")
    axes[2].set_xlabel("Optimizer step")
    fig.suptitle("IMAGEGEN-D1 training diagnostics")
    fig.tight_layout()
    plot_path = out / "training_diagnostics.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    result = summarize(rows, args.window)
    result["plot"] = str(plot_path)
    result_path = out / "training_summary.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
