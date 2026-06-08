"""Tests for adversarial, cycle, and identity losses."""

from __future__ import annotations

import torch

from fingerprint_aging.losses import (
    cycle_consistency_loss,
    discriminator_adversarial_loss,
    generator_adversarial_loss,
    identity_loss,
)


def test_discriminator_loss_scalar_finite() -> None:
    real = torch.randn(2, 1, 30, 30)
    fake = torch.randn(2, 1, 30, 30)
    loss = discriminator_adversarial_loss(real, fake)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_generator_loss_scalar_finite() -> None:
    fake = torch.randn(2, 1, 30, 30)
    loss = generator_adversarial_loss(fake)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_cycle_and_identity_losses() -> None:
    a = torch.randn(2, 1, 64, 64)
    b = a + 0.1 * torch.randn_like(a)
    cyc = cycle_consistency_loss(a, b, lambda_cycle=10.0)
    ident = identity_loss(a, b, lambda_identity=5.0)
    assert cyc.ndim == 0 and ident.ndim == 0
    assert cyc > 0 and ident > 0
    assert torch.isfinite(cyc) and torch.isfinite(ident)
