"""Train a CIFAR-10 class-conditioned diffusion U-Net.

This is a separate conditional experiment. It does not modify the
unconditional IMAGEGEN-D1 checkpoint or trainer.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-8, float(step + 1) / float(warmup_steps))
    progress = min(max((step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson07-root", type=Path, required=True,
                        help="Extracted Lesson 07 project, used for shared U-Net blocks and EMA")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "class_conditional_cifar10.yaml")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="Optional unconditional Lesson 07 checkpoint for weight initialization")
    parser.add_argument("--init-weights", choices=["online", "ema"], default="online")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume a class-conditional checkpoint created by this script")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "cifar10_class_conditional")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", choices=["on", "off"], default=None)
    args = parser.parse_args()

    lesson07_src = args.lesson07_root.expanduser().resolve() / "src"
    if not lesson07_src.is_dir():
        raise FileNotFoundError(f"Lesson 07 src directory not found: {lesson07_src}")
    sys.path.insert(0, str(lesson07_src))

    from imagegen.diffusion.schedule import DDPMSchedule
    from imagegen.training.ema import ExponentialMovingAverage
    from imagegen_ddim.conditioning import (
        ClassConditionedDiffusionUNet,
        drop_condition_labels,
        load_unconditional_initialization,
    )

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = dict(config["model"])
    training_cfg = config["training"]
    diffusion_cfg = config["diffusion"]
    num_classes = int(model_cfg.pop("num_classes", 10))
    if args.max_steps is not None:
        training_cfg["max_optimizer_steps"] = int(args.max_steps)
    if args.batch_size is not None:
        training_cfg["batch_size"] = int(args.batch_size)
    if args.num_workers is not None:
        training_cfg["num_workers"] = int(args.num_workers)
    if args.amp is not None:
        training_cfg["mixed_precision"] = args.amp == "on"

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    seed_everything(int(training_cfg.get("seed", 42)))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.CIFAR10(
        root=str(args.lesson07_root.expanduser().resolve() / "data"),
        train=True, download=True, transform=transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=int(training_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        persistent_workers=int(training_cfg.get("num_workers", 0)) > 0,
    )
    iterator = iter(loader)

    model = ClassConditionedDiffusionUNet(num_classes=num_classes, **model_cfg).to(device)
    if args.init_from is not None and args.resume is None:
        init_checkpoint = torch.load(args.init_from, map_location=device, weights_only=False)
        if args.init_weights == "online":
            init_state = init_checkpoint.get("model")
        else:
            ema_state = init_checkpoint.get("ema")
            init_state = ema_state.get("model") if isinstance(ema_state, dict) else None
        if init_state is None:
            raise KeyError(f"Initialization checkpoint lacks {args.init_weights} weights")
        load_unconditional_initialization(model, init_state)
        print("Initialized shared U-Net weights; class embedding starts at zero and must be trained.")

    schedule = DDPMSchedule(
        timesteps=int(diffusion_cfg["timesteps"]),
        beta_start=float(diffusion_cfg["beta_start"]),
        beta_end=float(diffusion_cfg["beta_end"]),
        schedule=str(diffusion_cfg.get("schedule", "linear")),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
        betas=tuple(training_cfg.get("betas", [0.9, 0.999])),
    )
    total_steps = int(training_cfg["max_optimizer_steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step, total_steps,
            int(training_cfg.get("warmup_steps", 500)),
            float(training_cfg.get("min_lr_ratio", 0.1)),
        ),
    )
    ema = ExponentialMovingAverage(model, float(training_cfg.get("ema_decay", 0.999)))
    amp_enabled = bool(training_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    step = 0
    epoch = 0
    if args.resume is not None:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        step = int(state.get("optimizer_step", 0))
        epoch = int(state.get("epoch", 0))
        if step >= total_steps:
            raise ValueError("Resume checkpoint already meets/exceeds --max-steps")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    log_path = args.output_dir / "training_log.csv"
    checkpoint_path = args.output_dir / "checkpoint_last.pt"
    if args.resume is None and (log_path.exists() or checkpoint_path.exists()):
        raise FileExistsError("Output directory already contains a run; choose a new directory or use --resume")

    accumulation = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    class_drop_probability = float(training_cfg.get("class_drop_probability", 0.1))
    clip_norm = float(training_cfg.get("gradient_clip_norm", 1.0))
    log_every = max(1, int(training_cfg.get("log_every_steps", 50)))
    checkpoint_every = max(1, int(training_cfg.get("checkpoint_every_steps", 1000)))
    log_exists = log_path.exists() and log_path.stat().st_size > 0

    model.train()
    with log_path.open("a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if not log_exists:
            writer.writerow(["optimizer_step", "epoch", "loss", "grad_norm", "learning_rate", "amp_scale"])
        while step < total_steps:
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for _ in range(accumulation):
                try:
                    images, labels = next(iterator)
                except StopIteration:
                    epoch += 1
                    iterator = iter(loader)
                    images, labels = next(iterator)
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                timesteps = torch.randint(0, schedule.timesteps, (images.shape[0],), device=device)
                noisy, target_noise = schedule.q_sample(images, timesteps)
                dropped_labels = drop_condition_labels(
                    labels,
                    num_classes=num_classes,
                    drop_probability=class_drop_probability,
                )
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    prediction = model(noisy, timesteps, dropped_labels)
                loss = torch.nn.functional.mse_loss(prediction.float(), target_noise.float())
                scaler.scale(loss / accumulation).backward()
                total_loss += float(loss.detach())

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if amp_enabled and scaler.get_scale() < old_scale:
                optimizer.zero_grad(set_to_none=True)
                print("AMP overflow: optimizer update skipped")
                continue

            step += 1
            scheduler.step()
            ema.update(model)
            mean_loss = total_loss / accumulation
            lr = float(optimizer.param_groups[0]["lr"])
            writer.writerow([step, epoch, f"{mean_loss:.8f}", f"{float(grad_norm):.8f}", f"{lr:.10f}", f"{scaler.get_scale():.1f}"])
            if step % log_every == 0 or step == 1:
                log_file.flush()
                print(f"step={step}/{total_steps} loss={mean_loss:.6f} grad_norm={float(grad_norm):.4f} lr={lr:.2e}")
            if step % checkpoint_every == 0 or step == total_steps:
                payload = {
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "optimizer_step": step,
                    "epoch": epoch,
                    "config": config,
                }
                temporary = checkpoint_path.with_suffix(".pt.tmp")
                torch.save(payload, temporary)
                temporary.replace(checkpoint_path)
                print(f"Saved checkpoint at step {step}: {checkpoint_path}")

    print(f"Conditional training completed. Log: {log_path}")


if __name__ == "__main__":
    main()
