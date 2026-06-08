"""Perceptual / feature matching losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def feature_matching_loss(
    real_features: torch.Tensor,
    fake_features: torch.Tensor,
) -> torch.Tensor:
    """L1 feature matching between intermediate activations."""
    return F.l1_loss(fake_features, real_features.detach())
