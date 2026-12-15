"""Shared checkpoint, dataset, and diffusion helpers for Lesson 08 scripts."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch


def attach_project(project_root: str | Path) -> Path:
    root = Path(project_root).expanduser().resolve()
    required = root / "src" / "imagegen" / "models" / "unet.py"
    if not required.exists():
        raise FileNotFoundError(
            f"Could not find {required}. Pass --project-root pointing to your "
            "extracted IMAGEGEN-AI Lesson 07 project."
        )
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root


def load_model_and_schedule(checkpoint_path: str | Path, project_root: str | Path,
                            device: torch.device, weights: str = "ema"):
    attach_project(project_root)
    from imagegen.models.unet import DiffusionUNet
    from imagegen.diffusion.schedule import DDPMSchedule

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict) or "model" not in config or "diffusion" not in config:
        raise ValueError("Checkpoint must contain config.model and config.diffusion")

    model = DiffusionUNet(**config["model"]).to(device)
    if weights == "online":
        state = checkpoint.get("model")
    elif weights == "ema":
        ema_state = checkpoint.get("ema")
        state = ema_state.get("model") if isinstance(ema_state, dict) else None
    else:
        raise ValueError("weights must be 'online' or 'ema'")
    if state is None:
        raise KeyError(f"Checkpoint does not contain requested {weights!r} weights")
    model.load_state_dict(state, strict=True)
    model.eval()

    diffusion_cfg = config["diffusion"]
    schedule = DDPMSchedule(
        timesteps=int(diffusion_cfg["timesteps"]),
        beta_start=float(diffusion_cfg["beta_start"]),
        beta_end=float(diffusion_cfg["beta_end"]),
        schedule=str(diffusion_cfg.get("schedule", "linear")),
    ).to(device)
    return model, schedule, checkpoint


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def images_minus1_to_uint8(images: torch.Tensor) -> torch.Tensor:
    return ((images.detach().float().clamp(-1, 1) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)


def images_01_to_uint8(images: torch.Tensor) -> torch.Tensor:
    return (images.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8)


def build_cifar_test_loader(batch_size: int, num_workers: int = 0):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    dataset = datasets.CIFAR10(
        root="./data", train=False, download=True,
        transform=transforms.ToTensor(),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())
