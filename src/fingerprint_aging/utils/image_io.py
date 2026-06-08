"""Pillow-based image load/save helpers."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def load_pil(path: Path | str) -> Image.Image:
    """Load an image into a concrete RGB or L `Image` (caller converts mode)."""
    p = Path(path)
    im = Image.open(p)
    im.load()
    return im


def save_pil(image: Image.Image, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    image.save(p, format="PNG")
