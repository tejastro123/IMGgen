"""Export Lesson 12 evaluation folders: real CIFAR-10 test split + generated samples.

Real side:      evaluation_data/real/<class_name>/<index>.png
Generated side: evaluation_data/generated/<class_name>/<index>.png

Class names are the ten CIFAR-10 labels; generated folders come from the
class-conditional checkpoint via DDIM with classifier-free guidance.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def export_real(split_root: Path, out_root: Path, limit: int) -> None:
    dataset = datasets.CIFAR10(
        root=str(split_root), train=False, download=True, transform=transforms.ToTensor()
    )
    counts = {name: 0 for name in CIFAR10_NAMES}
    for image, label in dataset:
        name = CIFAR10_NAMES[label]
        if counts[name] >= limit:
            continue
        class_dir = out_root / name
        class_dir.mkdir(parents=True, exist_ok=True)
        save_image(image, class_dir / f"{counts[name]:05d}.png")
        counts[name] += 1
    print(f"Real export: {out_root} ({sum(counts.values())} images)")


def export_generated(args: argparse.Namespace, out_root: Path) -> None:
    from imagegen.diffusion.schedule import DDPMSchedule
    from imagegen.models.unet import DiffusionUNet  # noqa: F401  (ensures package import order)
    from imagegen_ddim.conditioning import ClassConditionedDiffusionUNet
    from imagegen_ddim.sampling import sample_class_conditional_ddim

    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict) or "model" not in config or "diffusion" not in config:
        raise ValueError("Checkpoint must include config.model and config.diffusion")

    model_cfg = dict(config["model"])
    num_classes = int(model_cfg.pop("num_classes", 10))
    model = ClassConditionedDiffusionUNet(num_classes=num_classes, **model_cfg).to(args.device)
    if args.weights == "ema":
        ema_state = checkpoint.get("ema")
        state = ema_state.get("model") if isinstance(ema_state, dict) else None
    else:
        state = checkpoint.get("model")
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
    ).to(args.device)

    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    produced = 0
    total = num_classes * args.num_per_class
    for label in range(num_classes):
        class_dir = out_root / CIFAR10_NAMES[label]
        class_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        while written < args.num_per_class:
            batch = min(args.batch_size, args.num_per_class - written)
            labels = torch.full((batch,), label, dtype=torch.long, device=args.device)
            samples = sample_class_conditional_ddim(
                model, schedule, labels,
                num_classes=num_classes,
                inference_steps=args.steps,
                eta=args.eta,
                guidance_scale=args.guidance_scale,
                generator=generator,
            )
            for index in range(batch):
                save_image(samples[index], class_dir / f"{written + index:05d}.png")
            written += batch
            produced += batch
            if produced % (args.batch_size * 10) == 0 or produced == total:
                print(f"Generated {produced}/{total}")
    print(f"Generated export: {out_root} ({produced} images, "
          f"class={CIFAR10_NAMES} ckpt_step={checkpoint.get('optimizer_step')})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "cifar10_class_conditional" / "checkpoint_last.pt")
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--real-dir", type=Path, default=ROOT / "evaluation_data" / "real")
    parser.add_argument("--generated-dir", type=Path, default=ROOT / "evaluation_data" / "generated")
    parser.add_argument("--cifar-root", type=Path, default=ROOT / "data")
    parser.add_argument("--num-per-class", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--skip-generated", action="store_true")
    args = parser.parse_args()

    if args.num_per_class < 1 or args.batch_size < 1:
        parser.error("--num-per-class and --batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    device_name = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    args.device = torch.device(device_name)

    if not args.skip_real:
        export_real(args.cifar_root, args.real_dir.expanduser().resolve(), args.num_per_class)
    if not args.skip_generated:
        export_generated(args, args.generated_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
