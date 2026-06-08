"""Adversarial (GAN) losses using logits and ``BCEWithLogitsLoss``."""

from __future__ import annotations

import torch
import torch.nn as nn


def _bce() -> nn.BCEWithLogitsLoss:
    return nn.BCEWithLogitsLoss()


def discriminator_adversarial_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
) -> torch.Tensor:
    """
    Standard PatchGAN discriminator loss on real and fake patch logits.

    Returns ``0.5 * (BCE(real, 1) + BCE(fake, 0))``.
    """
    criterion = _bce()
    real_target = torch.ones_like(real_logits)
    fake_target = torch.zeros_like(fake_logits)
    loss_real = criterion(real_logits, real_target)
    loss_fake = criterion(fake_logits, fake_target)
    return 0.5 * (loss_real + loss_fake)


def generator_adversarial_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Generator tries to fool the discriminator: ``BCE(fake_logits, 1)``."""
    criterion = _bce()
    target = torch.ones_like(fake_logits)
    return criterion(fake_logits, target)
