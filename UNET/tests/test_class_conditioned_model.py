"""Optional integration test requiring the extracted Lesson 07 source tree.

Set IMAGEGEN_D1_ROOT to the Lesson 07 project directory before running pytest.
This test is provided as source only; it was not executed for this package.
"""
import os
import sys
from pathlib import Path

import pytest
import torch

lesson07_root = os.environ.get("IMAGEGEN_D1_ROOT")
if not lesson07_root:
    pytest.skip("Set IMAGEGEN_D1_ROOT to run Lesson 07 model integration test", allow_module_level=True)
source = str(Path(lesson07_root).expanduser().resolve() / "src")
sys.path.insert(0, source)

from imagegen_ddim.conditioning import ClassConditionedDiffusionUNet  # noqa: E402


def test_class_conditioned_model_output_shape():
    model = ClassConditionedDiffusionUNet(
        num_classes=10,
        in_channels=3,
        base_channels=16,
        channel_mults=(1, 2, 4),
        num_res_blocks=1,
        attention_levels=(1, 2),
        num_heads=4,
        dropout=0.0,
        time_dim=64,
    )
    images = torch.randn(2, 3, 32, 32)
    timesteps = torch.tensor([10, 100], dtype=torch.long)
    labels = torch.tensor([2, 7], dtype=torch.long)
    result = model(images, timesteps, labels)
    assert result.shape == images.shape
