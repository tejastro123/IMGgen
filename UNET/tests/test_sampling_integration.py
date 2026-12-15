"""Optional integration tests for the Lesson 10 conditional U-Net and schedule.

Set IMAGEGEN_D1_ROOT and IMAGEGEN_D1_L10_ROOT before running. Tests are included
as source only and are intentionally not executed while preparing this lesson.
"""
import os
import sys
from pathlib import Path

import pytest
import torch

lesson07_root = os.environ.get("IMAGEGEN_D1_ROOT")
lesson10_root = os.environ.get("IMAGEGEN_D1_L10_ROOT")
if not lesson07_root or not lesson10_root:
    pytest.skip("Set IMAGEGEN_D1_ROOT and IMAGEGEN_D1_L10_ROOT", allow_module_level=True)

sys.path.insert(0, str(Path(lesson07_root).expanduser().resolve() / "src"))
sys.path.insert(0, str(Path(lesson10_root).expanduser().resolve() / "src"))

from imagegen.diffusion.schedule import DDPMSchedule  # noqa: E402
from imagegen_ddim.conditioning import ClassConditionedDiffusionUNet  # noqa: E402
from conditional.sampling import sample_cfg_ddim  # noqa: E402


def _make_model():
    return ClassConditionedDiffusionUNet(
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


def test_cfg_sampler_output_shape_and_range():
    model = _make_model()
    schedule = DDPMSchedule(timesteps=20, beta_start=1e-4, beta_end=0.02)
    labels = torch.tensor([1, 7], dtype=torch.long)
    result = sample_cfg_ddim(
        model, schedule, labels, num_classes=10,
        inference_steps=5, eta=0.0, guidance_scale=1.5,
    )
    assert result.shape == (2, 3, 32, 32)
    assert torch.isfinite(result).all()
    assert result.min() >= -1.0 and result.max() <= 1.0
