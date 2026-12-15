"""Plot linear beta schedule and cumulative signal retention."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt
from imagegen.diffusion import DDPMSchedule

schedule = DDPMSchedule(timesteps=1000, schedule="linear")
steps = list(range(schedule.timesteps))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(steps, schedule.betas.numpy())
axes[0].set_title("Linear variance schedule")
axes[0].set_xlabel("Zero-based diffusion index")
axes[0].set_ylabel(r"$\beta_t$")
axes[0].grid(alpha=0.25)
axes[1].plot(steps, schedule.alpha_bars.numpy())
axes[1].set_title("Cumulative signal retention")
axes[1].set_xlabel("Zero-based diffusion index")
axes[1].set_ylabel(r"$\bar{\alpha}_t$")
axes[1].grid(alpha=0.25)
fig.suptitle("DDPM forward-process schedule · 1,000 transitions")
fig.tight_layout()
path = ROOT / "outputs" / "diffusion_schedule.png"
fig.savefig(path, dpi=180, bbox_inches="tight")
print(path)
