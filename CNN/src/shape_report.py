"""Print feature-map dimensions at key stages in the multi-scale denoiser."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from src.multiscale_denoiser import MultiScaleDenoiser, count_parameters


def main() -> None:
    model = MultiScaleDenoiser(base_channels=16).eval()
    watched = [
        ("input_conv", model.input_conv),
        ("encoder_stage_0", model.enc0[-1]),
        ("downsample_1", model.down1),
        ("encoder_stage_1", model.enc1[-1]),
        ("downsample_2", model.down2),
        ("bottleneck", model.bottleneck[-1]),
        ("upsample_1", model.up1),
        ("decoder_stage_1", model.dec1[-1]),
        ("upsample_0", model.up0),
        ("decoder_stage_0", model.dec0[-1]),
        ("output_conv", model.output_conv),
    ]
    records = []
    handles = []
    print("KEY FEATURE MAPS")
    print("-" * 68)
    for name, module in watched:
        def hook(_module, _inputs, output, layer_name=name):
            shape = tuple(output.shape)
            records.append({"stage": layer_name, "shape": list(shape)})
            print(f"{layer_name:20s} {shape}")
        handles.append(module.register_forward_hook(hook))
    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([17, 850])
    with torch.no_grad():
        y = model(x, t)
    for handle in handles:
        handle.remove()
    print("-" * 68)
    print("output:", tuple(y.shape))
    params = count_parameters(model)
    print("trainable parameters:", f"{params:,}")
    report = {"input": list(x.shape), "output": list(y.shape), "trainable_parameters": params, "stages": records}
    out = ROOT / "outputs" / "shape_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
