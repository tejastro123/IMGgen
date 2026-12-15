"""Checkpoint serialization and best-effort RNG restoration."""
from __future__ import annotations

import random
from pathlib import Path
import numpy as np
import torch


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # map_location may have moved these to the training device; the generators
    # require CPU ByteTensors.
    torch_state = state["torch"]
    if not torch.is_tensor(torch_state):
        torch_state = torch.as_tensor(torch_state, dtype=torch.uint8)
    torch.set_rng_state(torch_state.detach().to("cpu", torch.uint8))
    if torch.cuda.is_available() and "cuda" in state:
        cuda_states = [
            s.detach().to("cpu", torch.uint8) if torch.is_tensor(s) else s
            for s in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(path: str | Path, *, model, ema, optimizer, scaler,
                    optimizer_step: int, epoch: int, config: dict, scheduler=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "optimizer_step": int(optimizer_step),
        "epoch": int(epoch),
        "config": config,
        "rng_state": capture_rng_state(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, *, model, ema, optimizer, scaler,
                    device: torch.device | str, scheduler=None) -> tuple[int, int, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    ema.load_state_dict(checkpoint["ema"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if checkpoint.get("scaler"):
        scaler.load_state_dict(checkpoint["scaler"])
    if scheduler is not None and checkpoint.get("scheduler"):
        scheduler.load_state_dict(checkpoint["scheduler"])
    restore_rng_state(checkpoint.get("rng_state", {}))
    return int(checkpoint.get("optimizer_step", 0)), int(checkpoint.get("epoch", 0)), checkpoint.get("config", {})
