"""Tests for preprocessing and dataset loading (synthetic images only)."""

from __future__ import annotations

from pathlib import Path

import yaml
from PIL import Image

from fingerprint_aging.data.dataset import FingerprintDomainDataset
from fingerprint_aging.data.preprocess import (
    list_image_files,
    run_dataset_preparation,
    try_load_image,
)
from fingerprint_aging.data.transforms import build_eval_transforms
from fingerprint_aging.utils.config import DatasetSettings


def _write_png(path: Path, size: int = 40, gray: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (size, size), gray).save(path)


def test_list_image_files_recursive(tmp_path: Path) -> None:
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    _write_png(sub / "x.png")
    _write_png(tmp_path / "root.jpg")
    found = list_image_files(tmp_path, (".png", ".jpg"))
    assert len(found) == 2


def test_try_load_image_rejects_garbage(tmp_path: Path) -> None:
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a real png")
    assert try_load_image(bad) is None


def test_prepare_and_dataset_roundtrip(tmp_path: Path) -> None:
    raw_y = tmp_path / "data" / "raw" / "young"
    raw_a = tmp_path / "data" / "raw" / "aged"
    for i in range(12):
        _write_png(raw_y / f"y_{i:02d}.png", gray=10 + i)
        _write_png(raw_a / f"a_{i:02d}.png", gray=200 - i)

    cfg = {
        "data": {
            "root_dir": "data/processed",
            "young_dir": "data/processed/young",
            "aged_dir": "data/processed/aged",
            "raw_young_dir": "data/raw/young",
            "raw_aged_dir": "data/raw/aged",
            "image_size": 64,
            "channels": 1,
            "num_workers": 0,
            "train_ratio": 0.75,
            "val_ratio": 0.15,
            "seed": 7,
            "augment_train": False,
            "extensions": [".png"],
        }
    }
    cfg_path = tmp_path / "dataset.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    settings = DatasetSettings.from_mapping(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))

    summary = run_dataset_preparation(settings, cwd=tmp_path)
    assert summary.young.train + summary.young.val + summary.young.test == 12
    assert summary.aged.train + summary.aged.val + summary.aged.test == 12

    tfm = build_eval_transforms(image_size=64, channels=1)
    ds_y = FingerprintDomainDataset(
        tmp_path / "data" / "processed" / "young",
        split="train",
        channels=1,
        transform=tfm,
    )
    sample = ds_y[0]
    assert sample.shape == (1, 64, 64)
    assert float(sample.min()) >= -1.01 and float(sample.max()) <= 1.01
