"""Checkpoint save and load helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    global_step: int,
    model: nn.Module,
    optimizer_g: Optimizer,
    optimizer_d: Optimizer,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer_g: Optimizer | None = None,
    optimizer_d: Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer_g is not None and "optimizer_g" in payload:
        optimizer_g.load_state_dict(payload["optimizer_g"])
    if optimizer_d is not None and "optimizer_d" in payload:
        optimizer_d.load_state_dict(payload["optimizer_d"])
    return payload
