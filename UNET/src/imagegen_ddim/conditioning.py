"""Class-conditioning and classifier-free guidance utilities.

The class-conditioned model mirrors the Lesson 07 DiffusionUNet module names so
an unconditional checkpoint can be used as a *weight initialization*. The new
class embedding is newly initialized and must be trained with labels; loading an
unconditional checkpoint does not make it class-conditional by itself.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def drop_condition_labels(
    labels: torch.Tensor,
    *,
    num_classes: int,
    drop_probability: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace a random subset of class labels with the null-class index.

    The null class is represented by integer ``num_classes``; valid CIFAR-10
    labels remain 0..9. This is the training-time condition dropout used by
    classifier-free guidance.
    """
    if labels.ndim != 1:
        raise ValueError("labels must have shape [B]")
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    if not 0.0 <= drop_probability <= 1.0:
        raise ValueError("drop_probability must be in [0, 1]")
    if labels.dtype != torch.long:
        labels = labels.long()
    if torch.any(labels < 0) or torch.any(labels >= num_classes):
        raise ValueError("labels must contain class indices in [0, num_classes-1]")

    if drop_probability == 0.0:
        return labels
    if drop_probability == 1.0:
        return torch.full_like(labels, num_classes)
    mask = torch.rand(labels.shape, device=labels.device, generator=generator) < drop_probability
    return torch.where(mask, torch.full_like(labels, num_classes), labels)


def classifier_free_guidance(
    unconditional_prediction: torch.Tensor,
    conditional_prediction: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """Combine unconditional and conditional epsilon predictions.

    Convention: scale=0 returns unconditional prediction; scale=1 returns the
    conditional prediction. Larger values extrapolate away from the
    unconditional prediction and can increase condition adherence while
    reducing diversity or introducing artifacts.
    """
    if unconditional_prediction.shape != conditional_prediction.shape:
        raise ValueError("conditional and unconditional predictions must match in shape")
    return unconditional_prediction + float(guidance_scale) * (
        conditional_prediction - unconditional_prediction
    )


class ClassConditionedDiffusionUNet(nn.Module):
    """Lesson 07 U-Net with a learned class embedding added to the time embedding.

    The module names and architecture blocks are kept aligned with Lesson 07's
    DiffusionUNet so its unconditional weights can initialize this model using
    ``load_state_dict(..., strict=False)``. The only expected missing key is
    ``class_embedding.weight``.
    """

    def __init__(
        self,
        *,
        num_classes: int = 10,
        **unet_kwargs,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        try:
            from imagegen.models.unet import DiffusionUNet
        except ImportError as exc:
            raise ImportError(
                "Add the Lesson 07 project src directory to PYTHONPATH before "
                "constructing ClassConditionedDiffusionUNet."
            ) from exc

        # Build the exact unconditional architecture first. Re-registering its
        # submodules on this wrapper preserves the source checkpoint key names.
        base = DiffusionUNet(**unet_kwargs)
        self.in_channels = base.in_channels
        self.base_channels = base.base_channels
        self.channel_mults = base.channel_mults
        self.num_res_blocks = base.num_res_blocks
        self.attention_levels = base.attention_levels
        self.time_dim = base.time_dim
        self.time_embedding = base.time_embedding
        self.time_mlp = base.time_mlp
        self.stem = base.stem
        self.down_stages = base.down_stages
        self.downsamples = base.downsamples
        self.middle1 = base.middle1
        self.middle_attention = base.middle_attention
        self.middle2 = base.middle2
        self.up_stages = base.up_stages
        self.upsamples = base.upsamples
        self.output_norm = base.output_norm
        self.output_activation = base.output_activation
        self.output_conv = base.output_conv

        self.num_classes = int(num_classes)
        self.null_class = self.num_classes
        self.class_embedding = nn.Embedding(self.num_classes + 1, self.time_dim)
        nn.init.zeros_(self.class_embedding.weight)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,C,H,W], got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        if timesteps.ndim != 1 or timesteps.shape[0] != x.shape[0]:
            raise ValueError("timesteps must have shape [B] matching image batch")
        if labels.ndim != 1 or labels.shape[0] != x.shape[0]:
            raise ValueError("labels must have shape [B] matching image batch")
        if labels.dtype != torch.long:
            labels = labels.long()
        if torch.any(labels < 0) or torch.any(labels > self.null_class):
            raise ValueError(f"labels must be in [0, {self.null_class}]")

        if len(self.channel_mults) > 1:
            divisor = 2 ** (len(self.channel_mults) - 1)
            if x.shape[-2] % divisor or x.shape[-1] % divisor:
                raise ValueError(
                    f"Input dimensions must be divisible by {divisor}; "
                    f"got {tuple(x.shape[-2:])}"
                )

        time_embedding = self.time_embedding(timesteps)
        class_embedding = self.class_embedding(labels).to(dtype=time_embedding.dtype)
        time_embedding = self.time_mlp(time_embedding + class_embedding)

        x = self.stem(x)
        skip_features: list[torch.Tensor] = []
        for level, stage in enumerate(self.down_stages):
            x, stage_skips = stage(x, time_embedding)
            skip_features.extend(stage_skips)
            if level < len(self.downsamples):
                x = self.downsamples[level](x)

        x = self.middle1(x, time_embedding)
        x = self.middle_attention(x)
        x = self.middle2(x, time_embedding)

        for stage_index, stage in enumerate(self.up_stages):
            x = stage(x, skip_features, time_embedding)
            if stage_index < len(self.upsamples):
                if not skip_features:
                    raise RuntimeError("Cannot infer upsample target: skip stack is empty")
                target_size = skip_features[-1].shape[-2:]
                x = self.upsamples[stage_index](x, target_size)

        if skip_features:
            raise RuntimeError(f"U-Net left {len(skip_features)} unused skip tensors")
        return self.output_conv(self.output_activation(self.output_norm(x)))


def load_unconditional_initialization(
    model: ClassConditionedDiffusionUNet,
    unconditional_state: dict,
) -> None:
    """Load Lesson 07 weights, requiring only the new class embedding to miss."""
    result = model.load_state_dict(unconditional_state, strict=False)
    expected_missing = {"class_embedding.weight"}
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(
            "Unconditional checkpoint architecture does not match this model. "
            f"Missing={result.missing_keys}; unexpected={result.unexpected_keys}"
        )
