"""Tests for CycleGAN generators, discriminators, and composed model."""

from __future__ import annotations

import torch

from fingerprint_aging.models import (
    CycleGAN,
    PatchGANDiscriminator,
    UNetGenerator,
    build_discriminator,
    build_generator,
)


def test_unet_generator_forward_shape() -> None:
    gen = UNetGenerator(in_channels=1, out_channels=1, ngf=32, norm="instance")
    x = torch.randn(2, 1, 256, 256)
    y = gen(x)
    assert y.shape == (2, 1, 256, 256)
    assert float(y.detach().min()) >= -1.01 and float(y.detach().max()) <= 1.01


def test_patchgan_discriminator_forward_logits() -> None:
    disc = PatchGANDiscriminator(in_channels=1, ndf=32, norm="instance")
    x = torch.randn(2, 1, 256, 256)
    logits = disc(x)
    assert logits.ndim == 4
    assert logits.shape[0] == 2
    assert logits.shape[1] == 1


def test_cyclegan_forward_unpaired_batches() -> None:
    model = CycleGAN(in_channels=1, ngf=16, ndf=16, norm="instance")
    young = torch.randn(3, 1, 256, 256)
    aged = torch.randn(4, 1, 256, 256)
    out = model(young, aged)
    assert out.fake_aged.shape == (3, 1, 256, 256)
    assert out.fake_young.shape == (4, 1, 256, 256)
    assert out.cycle_young.shape == (3, 1, 256, 256)
    assert out.cycle_aged.shape == (4, 1, 256, 256)
    assert out.identity_young.shape == (3, 1, 256, 256)
    assert out.identity_aged.shape == (4, 1, 256, 256)


def test_build_factories_rgb() -> None:
    gen = build_generator(in_channels=3, out_channels=3, ngf=16, norm="instance", arch="unet")
    disc = build_discriminator(in_channels=3, ndf=16, norm="instance", arch="patchgan")
    x = torch.randn(1, 3, 256, 256)
    assert gen(x).shape == (1, 3, 256, 256)
    assert disc(x).shape[0] == 1
