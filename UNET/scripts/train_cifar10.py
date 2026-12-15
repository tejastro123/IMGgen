"""Train the custom IMAGEGEN-D1 DDPM U-Net on CIFAR-10.

Example:
  python scripts/train_cifar10.py --max-steps 1000
  python scripts/train_cifar10.py --resume outputs/cifar10_ddpm/checkpoint_last.pt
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

from imagegen.diffusion import DDPMSchedule
from imagegen.models import DiffusionUNet
from imagegen.training import ExponentialMovingAverage
from imagegen.training.checkpoint import load_checkpoint, save_checkpoint


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True


def build_loader(root: Path, batch_size: int, num_workers: int, device: torch.device,
                 horizontal_flip: bool, seed: int) -> DataLoader:
    ops = [transforms.RandomHorizontalFlip(p=0.5)] if horizontal_flip else []
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.CIFAR10(
        root=str(root / "data"), train=True, download=True,
        transform=transforms.Compose(ops),
    )
    generator = torch.Generator().manual_seed(seed)
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    loader = DataLoader(**kwargs)
    return loader


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-8, float(step + 1) / float(warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "ddpm_cifar10.yaml"))
    parser.add_argument("--max-steps", type=int, default=None, help="Override optimizer-step count")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "cifar10_ddpm"))
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--amp", choices=["on", "off"], default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_cfg, model_cfg, diffusion_cfg = config["training"], config["model"], config["diffusion"]
    if args.max_steps is not None:
        train_cfg["max_optimizer_steps"] = args.max_steps
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.num_workers is not None:
        train_cfg["num_workers"] = args.num_workers
    if args.amp is not None:
        train_cfg["mixed_precision"] = (args.amp == "on")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Use --device auto or cpu.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    seed_everything(int(train_cfg.get("seed", 42)), bool(train_cfg.get("deterministic", False)))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    loader = build_loader(
        ROOT, int(train_cfg["batch_size"]), int(train_cfg.get("num_workers", 0)),
        device, bool(config["data"].get("horizontal_flip", False)), int(train_cfg.get("seed", 42)),
    )
    data_iterator = iter(loader)
    epoch = 0

    model = DiffusionUNet(**model_cfg).to(device)
    schedule = DDPMSchedule(
        timesteps=int(diffusion_cfg["timesteps"]),
        beta_start=float(diffusion_cfg["beta_start"]),
        beta_end=float(diffusion_cfg["beta_end"]),
        schedule=str(diffusion_cfg.get("schedule", "linear")),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
    )
    total_steps = int(train_cfg["max_optimizer_steps"])
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step, total_steps,
            int(train_cfg.get("warmup_steps", 0)),
            float(train_cfg.get("min_lr_ratio", 0.1)),
        ),
    )
    ema = ExponentialMovingAverage(
        model, float(train_cfg.get("ema_decay", 0.9999)), warmup=True
    )
    amp_enabled = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    optimizer_step = 0
    if args.resume:
        # Read the checkpoint horizon before loading scheduler state. If the
        # requested horizon changes, we re-plan a continuation schedule from
        # the optimizer's saved learning rate rather than jumping to a new
        # cosine schedule based on the original base LR.
        resume_payload = torch.load(args.resume, map_location=device, weights_only=False)
        previous_training_cfg = resume_payload.get("config", {}).get("training", {})
        previous_horizon = previous_training_cfg.get("max_optimizer_steps")
        horizon_changed = (
            previous_horizon is not None
            and int(previous_horizon) != total_steps
        )
        optimizer_step, epoch, previous_config = load_checkpoint(
            args.resume, model=model, ema=ema, optimizer=optimizer,
            scaler=scaler, device=device, scheduler=None if horizon_changed else lr_scheduler,
        )
        print(f"Resumed from step {optimizer_step}, epoch {epoch}")
        if previous_config:
            for section in ("model", "diffusion", "data"):
                if previous_config.get(section) != config.get(section):
                    raise ValueError(f"Checkpoint {section} settings differ from current config")
            previous_training = previous_config.get("training", {})
            for key in (
                "batch_size", "gradient_accumulation_steps",
                "learning_rate", "weight_decay", "ema_decay",
            ):
                if previous_training.get(key) != train_cfg.get(key):
                    raise ValueError(
                        f"Checkpoint training.{key} differs from current config; "
                        "use a new output directory for a changed experiment."
                    )
        if optimizer_step >= total_steps:
            raise ValueError("Checkpoint already meets/exceeds max optimizer steps")
        if horizon_changed:
            remaining_steps = total_steps - optimizer_step
            minimum_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
            # The optimizer's LR was restored from the checkpoint. Keep it as
            # the continuation base and cosine-decay it over the remaining run.
            lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda step: minimum_ratio + (1.0 - minimum_ratio) *
                    0.5 * (1.0 + math.cos(math.pi * min(step, remaining_steps) / remaining_steps)),
            )
            print(
                f"Training horizon changed ({previous_horizon} -> {total_steps}); "
                f"continuing from saved LR {optimizer.param_groups[0]['lr']:.2e} "
                f"over {remaining_steps} remaining steps."
            )

    accumulation = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
    clip_norm = float(train_cfg.get("gradient_clip_norm", 1.0))
    log_every = max(1, int(train_cfg.get("log_every_steps", 50)))
    checkpoint_every = max(1, int(train_cfg.get("checkpoint_every_steps", 1000)))
    log_path = output_dir / "training_log.csv"
    checkpoint_path = output_dir / "checkpoint_last.pt"
    if not args.resume and (log_path.exists() or checkpoint_path.exists()):
        raise FileExistsError(
            f"Run directory already contains training state: {output_dir}. "
            "Use --resume with its checkpoint or choose a new --output-dir."
        )
    log_exists = log_path.exists() and log_path.stat().st_size > 0

    model.train()
    with log_path.open("a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if not log_exists:
            writer.writerow(["optimizer_step", "epoch", "loss", "grad_norm", "learning_rate", "amp_scale"])

        while optimizer_step < total_steps:
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            last_batch = None
            for _micro in range(accumulation):
                try:
                    images, _labels = next(data_iterator)
                except StopIteration:
                    epoch += 1
                    data_iterator = iter(loader)
                    images, _labels = next(data_iterator)
                last_batch = images.to(device, non_blocking=True)
                t = torch.randint(0, schedule.timesteps, (last_batch.shape[0],), device=device)
                x_t, target_noise = schedule.q_sample(last_batch, t)
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp_enabled
                ):
                    predicted_noise = model(x_t, t)
                loss = torch.nn.functional.mse_loss(predicted_noise.float(), target_noise.float())
                scaler.scale(loss / accumulation).backward()
                loss_total += float(loss.detach())

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            new_scale = scaler.get_scale()
            # A reduced scale means GradScaler skipped the update due to non-finite gradients.
            if amp_enabled and new_scale < old_scale:
                optimizer.zero_grad(set_to_none=True)
                print("Skipped optimizer update after AMP overflow; retrying.")
                continue

            optimizer_step += 1
            lr_scheduler.step()
            ema.update(model)
            mean_loss = loss_total / accumulation
            grad_norm_value = float(grad_norm.detach().cpu())
            current_lr = float(optimizer.param_groups[0]["lr"])
            writer.writerow([
                optimizer_step, epoch, f"{mean_loss:.8f}", f"{grad_norm_value:.8f}",
                f"{current_lr:.10f}", f"{new_scale:.1f}",
            ])
            if optimizer_step % log_every == 0 or optimizer_step == 1:
                log_file.flush()
                print(
                    f"step={optimizer_step}/{total_steps} epoch={epoch} "
                    f"loss={mean_loss:.6f} grad_norm={grad_norm_value:.4f} "
                    f"lr={current_lr:.2e} device={device} amp={amp_enabled}"
                )
            if optimizer_step % checkpoint_every == 0 or optimizer_step == total_steps:
                save_checkpoint(
                    checkpoint_path, model=model, ema=ema,
                    optimizer=optimizer, scaler=scaler, optimizer_step=optimizer_step,
                    epoch=epoch, config=config, scheduler=lr_scheduler,
                )
                print(f"Checkpoint saved at optimizer step {optimizer_step}")

    print(f"Training complete. Log: {log_path}")


if __name__ == "__main__":
    main()
