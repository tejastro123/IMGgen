"""Estimate k-NN feature-space precision/recall for CIFAR-10 DDPM samples."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import Inception_V3_Weights, inception_v3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.common import (build_cifar_test_loader, load_model_and_schedule,
                          resolve_device)
from tools.metrics import knn_precision_recall


class InceptionPoolFeatures(nn.Module):
    """TorchVision Inception-v3 pool features with explicit preprocessing."""
    def __init__(self) -> None:
        super().__init__()
        weights = Inception_V3_Weights.DEFAULT
        self.network = inception_v3(weights=weights, aux_logits=True, transform_input=False)
        self.network.fc = nn.Identity()
        self.network.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, images_01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images_01.clamp(0, 1), size=(299, 299), mode="bilinear",
                          align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        return self.network(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=["online", "ema"], default="ema")
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default="outputs/lesson08_diagnostics/precision_recall.json")
    args = parser.parse_args()
    if args.num_samples <= args.k or args.batch_size < 1:
        parser.error("num-samples must exceed k, and batch-size must be positive")

    device = resolve_device(args.device)
    model, schedule, checkpoint = load_model_and_schedule(
        args.checkpoint, args.project_root, device, args.weights
    )
    extractor = InceptionPoolFeatures().to(device).eval()
    loader = build_cifar_test_loader(args.batch_size)
    real_features = []
    count = 0
    for images, _labels in loader:
        if count >= args.num_samples:
            break
        take = min(images.shape[0], args.num_samples - count)
        features = extractor(images[:take].to(device)).float()
        real_features.append(features.cpu())
        count += take
    if count != args.num_samples:
        raise RuntimeError("Insufficient CIFAR-10 test images")

    from src.imagegen.diffusion.sampler import sample_ddpm
    generator = torch.Generator(device=device).manual_seed(args.seed)
    fake_features = []
    count = 0
    while count < args.num_samples:
        current = min(args.batch_size, args.num_samples - count)
        generated = sample_ddpm(model, schedule, (current, 3, 32, 32), device,
                                 generator=generator)
        generated_01 = (generated.clamp(-1, 1) + 1.0) / 2.0
        fake_features.append(extractor(generated_01).float().cpu())
        count += current
        print(f"Generated/evaluated {count}/{args.num_samples}")

    real = torch.cat(real_features, dim=0)
    fake = torch.cat(fake_features, dim=0)
    precision, recall = knn_precision_recall(real, fake, k=args.k)
    result = {
        "metric": "k-NN manifold precision and recall",
        "precision": precision,
        "recall": recall,
        "k": args.k,
        "feature_extractor": "TorchVision Inception-v3 pretrained ImageNet pool features (2048-D)",
        "preprocessing": "RGB [0,1], bilinear antialiased resize to 299x299, ImageNet normalization",
        "num_real": int(real.shape[0]),
        "num_generated": int(fake.shape[0]),
        "real_split": "CIFAR-10 test",
        "weights": args.weights,
        "checkpoint_step": checkpoint.get("optimizer_step"),
        "seed": args.seed,
        "device": str(device),
        "protocol_note": "Internal protocol; values are sensitive to feature extractor, sample count, k, and preprocessing.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
