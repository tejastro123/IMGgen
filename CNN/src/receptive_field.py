"""Analytical receptive-field calculations for sequential convolution/pooling paths."""
from __future__ import annotations
from collections.abc import Iterable


def receptive_field(layers: Iterable[tuple[int, int, int]]) -> list[dict[str, int]]:
    """Return receptive field and effective jump after each (kernel, stride, dilation).

    The calculation applies to a sequential path. Branches, interpolation and attention
    require graph-aware analysis and are discussed separately in the lesson notes.
    """
    rf, jump = 1, 1
    report = []
    for index, (kernel, stride, dilation) in enumerate(layers, start=1):
        if min(kernel, stride, dilation) < 1:
            raise ValueError("kernel, stride and dilation must be positive integers")
        rf += (kernel - 1) * dilation * jump
        jump *= stride
        report.append({"layer": index, "receptive_field": rf, "jump": jump})
    return report
