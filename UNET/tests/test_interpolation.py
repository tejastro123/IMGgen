"""Source tests for Lesson 10 interpolation utilities. Not executed here."""
import torch

from imagegen_ddim.interpolation import (
    linear_interpolate,
    make_interpolation_path,
    spherical_interpolate,
)


def test_linear_interpolation_endpoints_and_midpoint():
    a = torch.zeros(2, 3, 32, 32)
    b = torch.ones_like(a)
    assert torch.equal(linear_interpolate(a, b, 0.0), a)
    assert torch.equal(linear_interpolate(a, b, 1.0), b)
    assert torch.allclose(linear_interpolate(a, b, 0.5), torch.full_like(a, 0.5))


def test_spherical_interpolation_preserves_shape_and_finiteness():
    a = torch.randn(2, 3, 32, 32)
    b = torch.randn_like(a)
    result = spherical_interpolate(a, b, 0.4)
    assert result.shape == a.shape
    assert torch.isfinite(result).all()


def test_path_contains_exact_endpoints():
    a = torch.randn(1, 3, 32, 32)
    b = torch.randn_like(a)
    path = make_interpolation_path(a, b, 7, method="slerp")
    assert len(path) == 7
    assert torch.equal(path[0], a)
    assert torch.equal(path[-1], b)
