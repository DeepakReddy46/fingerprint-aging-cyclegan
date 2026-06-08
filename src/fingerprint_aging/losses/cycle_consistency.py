"""Cycle-consistency (L1) loss between originals and round-trip reconstructions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cycle_consistency_loss(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    *,
    lambda_cycle: float = 10.0,
) -> torch.Tensor:
    """``lambda_cycle * mean(|original - reconstructed|)``."""
    return lambda_cycle * F.l1_loss(original, reconstructed)
