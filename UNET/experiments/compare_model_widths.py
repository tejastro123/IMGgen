"""Compare parameter count and FP32 parameter storage across U-Net widths."""
from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imagegen.models import DiffusionUNet
from imagegen.models.unet import count_parameters


def main() -> None:
    rows = []
    for base in (8, 16, 24, 32):
        model = DiffusionUNet(
            base_channels=base, channel_mults=(1, 2, 4), num_res_blocks=2,
            attention_levels=(1, 2), num_heads=4, time_dim=base * 4,
        )
        params = count_parameters(model)
        rows.append({
            "base_channels": base,
            "channel_widths": f"{base},{base * 2},{base * 4}",
            "trainable_parameters": params,
            "float32_parameter_mib": f"{params * 4 / 1024**2:.3f}",
        })
    out = ROOT / "outputs" / "parameter_profile.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
