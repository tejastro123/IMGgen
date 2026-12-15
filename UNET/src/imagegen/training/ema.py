"""EMA model copy with a warm-up decay schedule.

Compatible with Lesson 07 checkpoints whose EMA state contains only
"decay" and "model". Old checkpoints start the warm-up counter at zero,
so the EMA quickly incorporates the trained online model after resuming.
"""
from __future__ import annotations

import copy
import torch
from torch import nn


class ExponentialMovingAverage:
    def __init__(
        self, model: nn.Module, decay: float = 0.9999, warmup: bool = False
    ) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.model = copy.deepcopy(model).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def effective_decay(self) -> float:
        if not self.warmup:
            return self.decay
        # Start with a short-memory average, then approach the configured decay.
        warmup_decay = (1.0 + self.num_updates) / (10.0 + self.num_updates)
        return min(self.decay, warmup_decay)

    @torch.no_grad()
    def update(self, source_model: nn.Module) -> None:
        decay = self.effective_decay()
        source_params = dict(source_model.named_parameters())
        for name, ema_parameter in self.model.named_parameters():
            ema_parameter.lerp_(source_params[name].detach(), 1.0 - decay)
        source_buffers = dict(source_model.named_buffers())
        for name, ema_buffer in self.model.named_buffers():
            if name in source_buffers:
                ema_buffer.copy_(source_buffers[name])
        self.num_updates += 1

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "model": self.model.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state["decay"])
        self.warmup = bool(state.get("warmup", self.warmup))
        # Lesson 07 checkpoints predate this counter; reset it so warm-up
        # rapidly replaces their potentially stale EMA weights with online weights.
        self.num_updates = int(state.get("num_updates", 0))
        self.model.load_state_dict(state["model"])
