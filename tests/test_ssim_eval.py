"""SSIM evaluation tests."""

from __future__ import annotations

import numpy as np

from fingerprint_aging.evaluation.ssim_eval import compute_ssim


def test_ssim_identical_images_near_one() -> None:
    img = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
    score = compute_ssim(img, img, data_range=255.0)
    assert 0.99 <= score <= 1.0


def test_ssim_different_images_valid_range() -> None:
    a = np.zeros((64, 64), dtype=np.uint8)
    b = np.full((64, 64), 255, dtype=np.uint8)
    score = compute_ssim(a, b, data_range=255.0)
    assert -1.0 <= score <= 1.0
