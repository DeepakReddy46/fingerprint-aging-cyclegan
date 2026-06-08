"""Raw image discovery, validation, resize, and processed export."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageOps

from fingerprint_aging.data.split_data import split_paths
from fingerprint_aging.utils.config import DatasetSettings
from fingerprint_aging.utils.image_io import load_pil, save_pil

logger = logging.getLogger(__name__)

DomainName = Literal["young", "aged"]


@dataclass
class DomainPreparationStats:
    train: int = 0
    val: int = 0
    test: int = 0
    skipped: list[str] = field(default_factory=list)


@dataclass
class PreparationSummary:
    young: DomainPreparationStats
    aged: DomainPreparationStats
    settings: dict[str, Any]


def list_image_files(root: Path, extensions: tuple[str, ...]) -> list[Path]:
    """Recursively list files under `root` matching extensions (case-insensitive)."""
    if not root.is_dir():
        return []
    exts = {e.lower() for e in extensions}
    out: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in exts:
            out.append(p)
    return sorted(out)


def try_load_image(path: Path) -> Image.Image | None:
    """Return a PIL image or ``None`` if the file is corrupt or unreadable."""
    errors: tuple[type[BaseException], ...] = (OSError, ValueError, SyntaxError)
    if hasattr(Image, "DecompressionBombError"):
        errors = (*errors, Image.DecompressionBombError)
    try:
        im = load_pil(path)
    except errors:
        return None
    try:
        im = ImageOps.exif_transpose(im)
    except (OSError, ValueError, SyntaxError):
        return None
    return im


def prepare_pil_for_export(image: Image.Image, *, image_size: int, channels: int) -> Image.Image:
    """Resize and convert to ``L`` (1 channel) or ``RGB`` (3 channels)."""
    if channels == 1:
        converted = image.convert("L")
    elif channels == 3:
        converted = image.convert("RGB")
    else:
        msg = f"channels must be 1 or 3, got {channels}"
        raise ValueError(msg)
    return converted.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)


def export_processed_png(source: Path, destination: Path, settings: DatasetSettings) -> bool:
    """Decode ``source``, resize, convert mode, save PNG to ``destination``."""
    im = try_load_image(source)
    if im is None:
        return False
    try:
        out = prepare_pil_for_export(im, image_size=settings.image_size, channels=settings.channels)
        dest = destination.with_suffix(".png")
        save_pil(out, dest)
    except (OSError, ValueError):
        return False
    return True


def _prepare_one_domain(
    raw_dir: Path,
    out_domain: Path,
    settings: DatasetSettings,
    domain: DomainName,
    rng: random.Random,
) -> DomainPreparationStats:
    stats = DomainPreparationStats()
    files = list_image_files(raw_dir, settings.extensions)
    if not files:
        logger.warning("No images found under %s (%s)", raw_dir, domain)
        return stats

    logger.info("Preparing domain %s: %s files from %s", domain, len(files), raw_dir)

    train_paths, val_paths, test_paths = split_paths(
        files,
        train_ratio=settings.train_ratio,
        val_ratio=settings.val_ratio,
        rng=rng,
    )

    def _copy_batch(split_name: str, batch: list[Path]) -> None:
        dest_root = out_domain / split_name
        dest_root.mkdir(parents=True, exist_ok=True)
        for src in batch:
            dest = dest_root / (src.stem + ".png")
            ok = export_processed_png(src, dest, settings)
            if ok:
                if split_name == "train":
                    stats.train += 1
                elif split_name == "val":
                    stats.val += 1
                else:
                    stats.test += 1
            else:
                stats.skipped.append(str(src))
                logger.warning("Skipped unreadable image: %s", src)

    _copy_batch("train", train_paths)
    _copy_batch("val", val_paths)
    _copy_batch("test", test_paths)
    return stats


def run_dataset_preparation(
    settings: DatasetSettings,
    *,
    cwd: Path | None = None,
) -> PreparationSummary:
    """
    Read raw young/aged folders, split, resize, normalize mode, write PNGs under
    ``young_dir`` / ``aged_dir`` with ``train|val|test`` subfolders.
    """
    base = cwd or Path.cwd()
    raw_young = (base / settings.raw_young_dir).resolve()
    raw_aged = (base / settings.raw_aged_dir).resolve()
    out_young = (base / settings.young_dir).resolve()
    out_aged = (base / settings.aged_dir).resolve()

    rng_y = random.Random(settings.seed)
    rng_a = random.Random(settings.seed + 1)

    young_stats = _prepare_one_domain(raw_young, out_young, settings, "young", rng_y)
    aged_stats = _prepare_one_domain(raw_aged, out_aged, settings, "aged", rng_a)

    summary = PreparationSummary(
        young=young_stats,
        aged=aged_stats,
        settings={
            "raw_young_dir": str(raw_young),
            "raw_aged_dir": str(raw_aged),
            "young_dir": str(out_young),
            "aged_dir": str(out_aged),
            "image_size": settings.image_size,
            "channels": settings.channels,
            "train_ratio": settings.train_ratio,
            "val_ratio": settings.val_ratio,
            "seed": settings.seed,
        },
    )
    return summary


def write_summary_json(summary: PreparationSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")


def preparation_summary_to_dict(summary: PreparationSummary) -> dict[str, Any]:
    return asdict(summary)
