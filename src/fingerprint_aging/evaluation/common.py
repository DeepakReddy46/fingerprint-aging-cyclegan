"""Shared helpers for metric evaluation on image folders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImagePair:
    """Matched original / companion image paths (same filename stem)."""

    image_id: str
    original: Path
    companion: Path


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        msg = f"Directory does not exist: {directory}"
        raise FileNotFoundError(msg)
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def pair_images_by_stem(original_dir: Path, companion_dir: Path) -> list[ImagePair]:
    """Pair files that share the same stem (e.g. ``foo.png`` with ``foo.png``)."""
    originals = {p.stem: p for p in list_images(original_dir)}
    companions = {p.stem: p for p in list_images(companion_dir)}
    common = sorted(set(originals) & set(companions))
    if not common:
        msg = f"No matching image stems between {original_dir} and {companion_dir}"
        raise ValueError(msg)
    return [
        ImagePair(image_id=stem, original=originals[stem], companion=companions[stem])
        for stem in common
    ]


def load_grayscale_uint8(path: Path | str) -> np.ndarray:
    """Load an image as 2-D ``uint8`` grayscale."""
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        msg = f"Failed to read image: {path}"
        raise ValueError(msg)
    return arr


def resize_to_match(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Resize ``target`` to ``reference`` spatial dimensions if needed."""
    if target.shape == reference.shape:
        return target
    h, w = reference.shape[:2]
    return cv2.resize(target, (w, h), interpolation=cv2.INTER_AREA)
