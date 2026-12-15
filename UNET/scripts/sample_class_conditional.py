"""Generate CIFAR-10 class-conditioned samples from a Lesson 10 checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson07-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Class-conditional checkpoint produced by train_class_conditional.py")
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--repeat", type=int, default=1,
                        help="Number of samples per requested class")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "class_conditional_grid.png")
    args = parser.parse_args()

    lesson07_src = args.lesson07_root.expanduser().resolve() / "src"
    if not lesson07_src.is_dir():
        raise FileNotFoundError(f"Lesson 07 src directory not found: {lesson07_src}")
    sys.path.insert(0, str(lesson07_src))

    from imagegen.diffusion.schedule import DDPMSchedule
    from imagegen_ddim.conditioning import ClassConditionedDiffusionUNet
    from imagegen_ddim.sampling import sample_class_conditional_ddim

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict) or "model" not in config or "diffusion" not in config:
        raise ValueError("Checkpoint must include config.model and config.diffusion")

    model_cfg = dict(config["model"])
    num_classes = int(model_cfg.pop("num_classes", 10))
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if not args.classes or any(label < 0 or label >= num_classes for label in args.classes):
        parser.error(f"--classes must contain class indices from 0 to {num_classes - 1}")

    model = ClassConditionedDiffusionUNet(num_classes=num_classes, **model_cfg).to(device)
    if args.weights == "online":
        state = checkpoint.get("model")
    else:
        ema_state = checkpoint.get("ema")
        state = ema_state.get("model") if isinstance(ema_state, dict) else None
    if state is None:
        raise KeyError(f"Checkpoint does not contain {args.weights} weights")
    model.load_state_dict(state, strict=True)
    model.eval()

    diffusion_cfg = config["diffusion"]
    schedule = DDPMSchedule(
        timesteps=int(diffusion_cfg["timesteps"]),
        beta_start=float(diffusion_cfg["beta_start"]),
        beta_end=float(diffusion_cfg["beta_end"]),
        schedule=str(diffusion_cfg.get("schedule", "linear")),
    ).to(device)
    labels = torch.tensor(
        [label for _ in range(args.repeat) for label in args.classes],
        dtype=torch.long, device=device,
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    samples = sample_class_conditional_ddim(
        model, schedule, labels,
        num_classes=num_classes,
        inference_steps=args.steps,
        eta=args.eta,
        guidance_scale=args.guidance_scale,
        generator=generator,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        samples.cpu(), args.output,
        nrow=len(args.classes), normalize=True, value_range=(-1, 1),
    )
    readable = [CIFAR10_NAMES[label] if label < len(CIFAR10_NAMES) else str(label) for label in args.classes]
    print(f"Saved {len(samples)} samples to {args.output}")
    print(f"classes={readable}; steps={args.steps}; guidance={args.guidance_scale}; weights={args.weights}")


if __name__ == "__main__":
    main()
