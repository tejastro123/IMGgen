"""Unit-test source for DDIM sampler; run only when you choose to validate it."""
from __future__ import annotations

import torch
from torch import nn

from imagegen.diffusion.schedule import DDPMSchedule
from imagegen_ddim.sampler import make_inference_timesteps, sample_ddim


class ZeroEpsilonModel(nn.Module):
    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def test_uniform_timestep_path_has_requested_length_and_endpoints() -> None:
    indices = make_inference_timesteps(1000, 50)
    assert indices.numel() == 50
    assert indices[0].item() == 0
    assert indices[-1].item() == 999
    assert indices.unique().numel() == 50


def test_ddim_output_shape_and_range() -> None:
    model = ZeroEpsilonModel()
    schedule = DDPMSchedule(timesteps=20)
    output = sample_ddim(
        model, schedule, (2, 3, 32, 32), "cpu",
        inference_steps=5, eta=0.0,
        generator=torch.Generator().manual_seed(7),
    )
    assert output.shape == (2, 3, 32, 32)
    assert torch.isfinite(output).all()
    assert output.min() >= -1.0 and output.max() <= 1.0


def test_eta_zero_is_deterministic_for_same_initial_seed() -> None:
    model = ZeroEpsilonModel()
    schedule = DDPMSchedule(timesteps=20)
    first = sample_ddim(
        model, schedule, (1, 3, 8, 8), "cpu", inference_steps=6, eta=0.0,
        generator=torch.Generator().manual_seed(123),
    )
    second = sample_ddim(
        model, schedule, (1, 3, 8, 8), "cpu", inference_steps=6, eta=0.0,
        generator=torch.Generator().manual_seed(123),
    )
    assert torch.equal(first, second)


def test_model_training_state_is_restored() -> None:
    model = ZeroEpsilonModel().train()
    schedule = DDPMSchedule(timesteps=20)
    sample_ddim(
        model, schedule, (1, 3, 8, 8), "cpu", inference_steps=4,
        generator=torch.Generator().manual_seed(2),
    )
    assert model.training


def test_invalid_step_budget_is_rejected() -> None:
    try:
        make_inference_timesteps(20, 21)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for inference_steps > training_timesteps")
