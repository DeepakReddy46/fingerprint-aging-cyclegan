"""Side-by-side qualitative comparison figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fingerprint_aging.evaluation.common import ImagePair, load_grayscale_uint8, resize_to_match


def save_comparison_figure(
    pair: ImagePair,
    path: Path,
    *,
    title: str = "Comparison",
) -> None:
    """Save original | companion grayscale comparison."""
    original = load_grayscale_uint8(pair.original)
    companion = resize_to_match(original, load_grayscale_uint8(pair.companion))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(companion, cmap="gray")
    axes[1].set_title("Companion")
    axes[1].axis("off")
    fig.suptitle(f"{title}: {pair.image_id}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_triplet_comparison_figure(
    *,
    original: np.ndarray,
    generated: np.ndarray,
    reconstructed: np.ndarray,
    path: Path,
    title: str,
) -> None:
    """Save original | generated | reconstructed grid."""
    generated = resize_to_match(original, generated)
    reconstructed = resize_to_match(original, reconstructed)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, label in zip(
        axes,
        (original, generated, reconstructed),
        ("Original", "Generated", "Reconstructed"),
        strict=True,
    ):
        ax.imshow(img, cmap="gray")
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
