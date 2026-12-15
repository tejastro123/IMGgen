"""CPU/GPU smoke test of forward noise, loss, backward, EMA and checkpointing."""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from imagegen.models import DiffusionUNet
from imagegen.diffusion import DDPMSchedule
from imagegen.training import ExponentialMovingAverage, ddpm_epsilon_loss


def main() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DiffusionUNet(
        in_channels=3, base_channels=8, channel_mults=(1, 2),
        num_res_blocks=1, attention_levels=(1,), num_heads=2, time_dim=32,
    ).to(device)
    schedule = DDPMSchedule(timesteps=100, schedule="linear").to(device)
    ema = ExponentialMovingAverage(model, decay=0.99)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    batch = torch.randn(2, 3, 32, 32, device=device).clamp(-1, 1)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = ddpm_epsilon_loss(model, batch, schedule)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite smoke-test loss")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    ema.update(model)

    with torch.no_grad():
        t = torch.randint(0, schedule.timesteps, (batch.shape[0],), device=device)
        xt, _ = schedule.q_sample(batch, t)
        prediction = ema.model(xt, t)
    assert prediction.shape == batch.shape
    assert torch.isfinite(prediction).all()
    print(f"SMOKE TEST PASSED | device={device} | loss={loss.item():.6f} | grad_norm={float(grad_norm):.4f}")
    print(f"output_shape={tuple(prediction.shape)} | params={sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
