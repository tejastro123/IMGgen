"""IMAGEGEN-AI Lesson 10: interpolation and class-conditioning foundations."""

from .conditioning import (
    ClassConditionedDiffusionUNet,
    classifier_free_guidance,
    drop_condition_labels,
    load_unconditional_initialization,
)
from .interpolation import (
    linear_interpolate,
    make_interpolation_path,
    spherical_interpolate,
)
from .sampling import sample_class_conditional_ddim

__all__ = [
    "ClassConditionedDiffusionUNet",
    "classifier_free_guidance",
    "drop_condition_labels",
    "load_unconditional_initialization",
    "linear_interpolate",
    "make_interpolation_path",
    "sample_class_conditional_ddim",
    "spherical_interpolate",
]
