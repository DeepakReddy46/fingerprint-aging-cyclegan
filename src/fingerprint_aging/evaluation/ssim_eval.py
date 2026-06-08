"""Structural similarity (SSIM) evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

from fingerprint_aging.evaluation.common import ImagePair, load_grayscale_uint8, resize_to_match


def compute_ssim(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    data_range: float = 255.0,
) -> float:
    """SSIM between two grayscale images (resizes ``image_b`` to match ``image_a``)."""
    b = resize_to_match(image_a, image_b)
    score = structural_similarity(image_a, b, data_range=data_range)
    return float(score)


def evaluate_ssim_pair(
    pair: ImagePair,
    *,
    data_range: float = 255.0,
) -> dict[str, float | str]:
    original = load_grayscale_uint8(pair.original)
    companion = load_grayscale_uint8(pair.companion)
    score = compute_ssim(original, companion, data_range=data_range)
    return {
        "image_id": pair.image_id,
        "ssim": score,
        "original_path": str(pair.original),
        "companion_path": str(pair.companion),
    }


def evaluate_ssim_pairs(
    pairs: list[ImagePair],
    *,
    data_range: float = 255.0,
) -> list[dict[str, float | str]]:
    return [evaluate_ssim_pair(p, data_range=data_range) for p in pairs]


def summarize_ssim(rows: list[dict[str, float | str]]) -> float:
    if not rows:
        return float("nan")
    return float(np.mean([float(r["ssim"]) for r in rows]))


def write_ssim_csv(rows: list[dict[str, float | str]], path: Path) -> None:
    fieldnames = ["image_id", "ssim", "original_path", "companion_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})
