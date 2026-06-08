"""Tests for tensor transforms."""

from __future__ import annotations

from PIL import Image

from fingerprint_aging.data.transforms import (
    assert_tensor_normalized_range,
    build_eval_transforms,
    build_train_transforms,
)


def test_eval_transform_grayscale_range() -> None:
    tfm = build_eval_transforms(image_size=128, channels=1)
    im = Image.new("L", (200, 100), 128)
    t = tfm(im)
    assert t.shape == (1, 128, 128)
    assert_tensor_normalized_range(t, atol=0.02)


def test_train_augment_does_not_break_shape() -> None:
    tfm = build_train_transforms(image_size=64, channels=1, augment=True)
    im = Image.new("L", (90, 90), 200)
    t = tfm(im)
    assert t.shape == (1, 64, 64)
    assert_tensor_normalized_range(t, atol=0.05)


def test_rgb_channels() -> None:
    tfm = build_eval_transforms(image_size=32, channels=3)
    im = Image.new("RGB", (40, 60), (10, 128, 240))
    t = tfm(im)
    assert t.shape == (3, 32, 32)
    assert_tensor_normalized_range(t, atol=0.02)
