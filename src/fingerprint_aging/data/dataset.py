"""PyTorch ``Dataset`` for one fingerprint domain (e.g. processed young train split)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


class FingerprintDomainDataset(Dataset):
    """
    Loads images from ``root / split`` (or ``root`` if ``split`` is ``None``).

    Each sample is a ``FloatTensor`` shaped ``[C, H, W]`` with values in ``[-1, 1]``
    after ``transform`` (use :func:`fingerprint_aging.data.transforms.build_train_transforms`
    or :func:`fingerprint_aging.data.transforms.build_eval_transforms`).
    """

    def __init__(
        self,
        root: Path | str,
        *,
        split: str | None = "train",
        channels: int,
        transform: Callable[[Image.Image], torch.Tensor],
        extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"),
    ) -> None:
        if channels not in (1, 3):
            msg = f"channels must be 1 or 3, got {channels}"
            raise ValueError(msg)
        self.root = Path(root)
        self.split = split
        self.channels = channels
        self.transform = transform
        self.extensions = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions)
        base = self.root / split if split is not None else self.root
        if not base.is_dir():
            msg = f"Dataset directory does not exist: {base}"
            raise FileNotFoundError(msg)
        self._paths = self._list_images(base, self.extensions)
        if not self._paths:
            msg = f"No images with extensions {self.extensions} under {base}"
            raise ValueError(msg)

    @staticmethod
    def _list_images(folder: Path, extensions: tuple[str, ...]) -> list[Path]:
        ext_set = {e.lower() for e in extensions}
        return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ext_set)

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self._paths[index]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("L" if self.channels == 1 else "RGB")
            tensor = self.transform(im)
        return tensor

    @property
    def image_paths(self) -> list[Path]:
        """Read-only view of underlying file paths (for debugging or logging)."""
        return list(self._paths)
