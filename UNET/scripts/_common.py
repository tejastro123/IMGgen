"""Shared loading and batching utilities for Lesson 11 command-line scripts."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def attach_sources(lesson07_root: Path, lesson10_root: Path, lesson11_root: Path) -> None:
    paths = [
        lesson07_root.expanduser().resolve() / "src",
        lesson10_root.expanduser().resolve() / "src",
        lesson11_root.expanduser().resolve() / "src",
    ]
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(f"Required source directory not found: {path}")
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def load_conditional_model_and_schedule(
    *,
    lesson07_root: Path,
    lesson10_root: Path,
    lesson11_root: Path,
    checkpoint_path: Path,
    weights: str,
    device: torch.device,
):
    attach_sources(lesson07_root, lesson10_root, lesson11_root)
    from imagegen.diffusion.schedule import DDPMSchedule
    from imagegen_ddim.conditioning import ClassConditionedDiffusionUNet

    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict) or "model" not in config or "diffusion" not in config:
        raise ValueError("Checkpoint must contain config.model and config.diffusion")

    model_config = dict(config["model"])
    num_classes = int(model_config.pop("num_classes", 10))
    model = ClassConditionedDiffusionUNet(
        num_classes=num_classes, **model_config
    ).to(device)
    if weights == "online":
        state = checkpoint.get("model")
    elif weights == "ema":
        ema_state = checkpoint.get("ema")
        state = ema_state.get("model") if isinstance(ema_state, dict) else None
    else:
        raise ValueError("weights must be 'online' or 'ema'")
    if state is None:
        raise KeyError(f"Checkpoint does not contain {weights!r} weights")
    model.load_state_dict(state, strict=True)
    model.eval()

    diffusion_config = config["diffusion"]
    schedule = DDPMSchedule(
        timesteps=int(diffusion_config["timesteps"]),
        beta_start=float(diffusion_config["beta_start"]),
        beta_end=float(diffusion_config["beta_end"]),
        schedule=str(diffusion_config.get("schedule", "linear")),
    ).to(device)
    return model, schedule, num_classes, checkpoint


def make_initial_noise(
    count: int,
    *,
    image_shape: tuple[int, int, int],
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(int(seed))
    return torch.randn(
        (count, *image_shape), device=device, generator=generator, dtype=torch.float32
    )


def generate_in_chunks(
    model,
    schedule,
    labels: torch.Tensor,
    initial_noise: torch.Tensor,
    *,
    num_classes: int,
    batch_size: int,
    inference_steps: int,
    eta: float,
    guidance_scale: float,
    guidance_rescale: float,
    batch_mode: str,
    seed: int,
):
    from conditional.sampling import sample_cfg_ddim

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    results = []
    for start in range(0, labels.shape[0], batch_size):
        stop = min(start + batch_size, labels.shape[0])
        # Re-seed each chunk deterministically. For eta=0, no reverse noise is drawn.
        generator = torch.Generator(device=labels.device).manual_seed(seed + start)
        result = sample_cfg_ddim(
            model,
            schedule,
            labels[start:stop],
            num_classes=num_classes,
            inference_steps=inference_steps,
            eta=eta,
            guidance_scale=guidance_scale,
            guidance_rescale=guidance_rescale,
            initial_noise=initial_noise[start:stop],
            generator=generator,
            batch_mode=batch_mode,
        )
        results.append(result.cpu())
    return torch.cat(results, dim=0)


def save_grid(samples: torch.Tensor, output: Path, nrow: int) -> None:
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(samples, output, nrow=nrow, normalize=True, value_range=(-1, 1))
