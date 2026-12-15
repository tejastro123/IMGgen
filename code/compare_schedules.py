"""Plot DDPM beta, cumulative-alpha, and nominal-SNR schedules."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from noise_scheduler import NoiseScheduleConfig, NoiseScheduler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("outputs/schedule_comparison.png"))
    parser.add_argument("--summary-output", type=Path, default=Path("outputs/schedule_summary.csv"))
    args = parser.parse_args()

    schedulers = {
        name: NoiseScheduler(
            NoiseScheduleConfig(num_steps=args.timesteps, schedule_type=name)
        )
        for name in ("linear", "cosine")
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, scheduler in schedulers.items():
        steps = range(1, scheduler.num_steps + 1)
        axes[0].plot(steps, scheduler.betas.cpu().numpy(), label=name)
        axes[1].plot(steps, scheduler.alphas_cumprod.cpu().numpy(), label=name)
        axes[2].plot(steps, scheduler.nominal_snr().cpu().numpy(), label=name)

    axes[0].set_title(r"Transition variance $\beta_t$")
    axes[0].set_xlabel("Paper timestep")
    axes[0].set_ylabel("Variance")
    axes[1].set_title(r"Cumulative signal retention $\bar{\alpha}_t$")
    axes[1].set_xlabel("Paper timestep")
    axes[1].set_ylabel("Coefficient squared")
    axes[2].set_title("Nominal SNR")
    axes[2].set_xlabel("Paper timestep")
    axes[2].set_ylabel("SNR")
    axes[2].set_yscale("log")

    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()

    fig.suptitle(f"DDPM noise schedule comparison (T={args.timesteps})")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"Saved schedule comparison to: {args.output.resolve()}")

    summary_rows = []
    for name, scheduler in schedulers.items():
        print(f"\n{name.upper()} schedule")
        print(f"terminal alpha_bar: {scheduler.alphas_cumprod[-1].item():.8g}")
        print(f"terminal nominal SNR: {scheduler.nominal_snr()[-1].item():.8g}")
        for row in scheduler.schedule_summary((0, 99, 499, 999)):
            row = {"schedule": name, **row}
            summary_rows.append(row)
            print(row)

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved numeric schedule summary to: {args.summary_output.resolve()}")


if __name__ == "__main__":
    main()
