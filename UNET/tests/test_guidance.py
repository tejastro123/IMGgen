"""Unit tests for CFG algebra and standard-deviation rescaling."""
import pytest
import torch

from conditional.guidance import (
    combine_cfg_predictions,
    rescale_guided_prediction,
)


def test_scale_zero_returns_unconditional():
    uncond = torch.randn(2, 3, 8, 8)
    cond = torch.randn_like(uncond)
    result = combine_cfg_predictions(uncond, cond, 0.0)
    assert torch.equal(result, uncond)


def test_scale_one_returns_conditional():
    uncond = torch.randn(2, 3, 8, 8)
    cond = torch.randn_like(uncond)
    result = combine_cfg_predictions(uncond, cond, 1.0)
    assert torch.allclose(result, cond)


def test_guidance_extrapolates_for_scale_above_one():
    uncond = torch.zeros(1, 1, 2, 2)
    cond = torch.ones_like(uncond)
    result = combine_cfg_predictions(uncond, cond, 2.0)
    assert torch.allclose(result, torch.full_like(cond, 2.0))


def test_guidance_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        combine_cfg_predictions(torch.zeros(1, 2), torch.zeros(1, 3), 1.0)


def test_guidance_rejects_negative_scale():
    value = torch.zeros(1, 1, 2, 2)
    with pytest.raises(ValueError):
        combine_cfg_predictions(value, value, -0.1)


def test_rescale_zero_is_identity():
    guided = torch.randn(2, 3, 8, 8)
    conditional = torch.randn_like(guided)
    result = rescale_guided_prediction(guided, conditional, 0.0)
    assert torch.equal(result, guided)


def test_full_rescale_matches_conditional_per_sample_std():
    guided = torch.randn(2, 3, 8, 8) * 4.0
    conditional = torch.randn_like(guided)
    result = rescale_guided_prediction(guided, conditional, 1.0)
    dims = (1, 2, 3)
    assert torch.allclose(
        result.std(dim=dims, unbiased=False),
        conditional.std(dim=dims, unbiased=False),
        atol=1e-4,
    )


def test_rescale_rejects_invalid_fraction():
    value = torch.randn(1, 3, 8, 8)
    with pytest.raises(ValueError):
        rescale_guided_prediction(value, value, 1.5)
