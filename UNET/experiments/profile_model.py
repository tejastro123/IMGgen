"""Report parameter count, approximate parameter storage and tensor contract."""
from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
import yaml
from imagegen.models import DiffusionUNet

config = yaml.safe_load((ROOT / "configs" / "ddpm_cifar10.yaml").read_text(encoding="utf-8"))
model = DiffusionUNet(**config["model"]).eval()
parameters = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
parameter_bytes_fp32 = parameters * 4
with torch.no_grad():
    dummy = torch.randn(1, 3, 32, 32)
    t = torch.zeros(1, dtype=torch.long)
    output = model(dummy, t)
rows = [
    ("total_parameters", parameters),
    ("trainable_parameters", trainable),
    ("parameter_storage_fp32_bytes", parameter_bytes_fp32),
    ("parameter_storage_fp32_mib", parameter_bytes_fp32 / (1024 ** 2)),
    ("input_shape", str(tuple(dummy.shape))),
    ("output_shape", str(tuple(output.shape))),
]
path = ROOT / "outputs" / "model_profile.csv"
with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])
    writer.writerows(rows)
print("\n".join(f"{key}: {value}" for key, value in rows))
print(f"Saved {path}")
