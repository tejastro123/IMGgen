"""Generate a receptive-field report for the encoder contracting path."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.receptive_field import receptive_field


def main() -> None:
    # Stem, four 3x3 residual convolutions at each of two encoder levels,
    # two stride-2 downsamplers, and four bottleneck convolutions.
    layers = [
        (3, 1, 1),  # stem
        (3, 1, 1), (3, 1, 1), (3, 1, 1), (3, 1, 1),  # 32x32 encoder
        (3, 2, 1),  # downsample to ~16x16
        (3, 1, 1), (3, 1, 1), (3, 1, 1), (3, 1, 1),  # 16x16 encoder
        (3, 2, 1),  # downsample to ~8x8
        (3, 1, 1), (3, 1, 1), (3, 1, 1), (3, 1, 1),  # bottleneck
    ]
    report = receptive_field(layers)
    out = ROOT / "outputs" / "receptive_field_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for item in report:
        print(f"layer {item['layer']:02d}: RF={item['receptive_field']:3d}, jump={item['jump']}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
