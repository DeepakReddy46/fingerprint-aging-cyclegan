"""Inference smoke test on a tiny trained checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import yaml
from PIL import Image

from fingerprint_aging.data.preprocess import run_dataset_preparation
from fingerprint_aging.inference.batch_translate import translate_folder
from fingerprint_aging.training.train_cyclegan import run_training
from fingerprint_aging.utils.config import DatasetSettings, TrainSettings


def _write_png(path: Path, size: int = 256, gray: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (size, size), gray).save(path)


def test_translate_folder_after_training(tmp_path: Path) -> None:
    raw_y = tmp_path / "data" / "raw" / "young"
    raw_a = tmp_path / "data" / "raw" / "aged"
    for i in range(3):
        _write_png(raw_y / f"y_{i}.png", gray=20 + i)
        _write_png(raw_a / f"a_{i}.png", gray=200 - i)

    ds = DatasetSettings(
        root_dir="data/processed",
        young_dir="data/processed/young",
        aged_dir="data/processed/aged",
        raw_young_dir="data/raw/young",
        raw_aged_dir="data/raw/aged",
        image_size=256,
        channels=1,
        num_workers=0,
        train_ratio=0.85,
        val_ratio=0.0,
        seed=3,
        augment_train=False,
        extensions=(".png",),
    )
    run_dataset_preparation(ds, cwd=tmp_path)

    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text("project: {name: t, seed: 3, device: cpu}\n", encoding="utf-8")
    settings = TrainSettings(
        project_name="t",
        seed=3,
        device="cpu",
        young_dir="data/processed/young",
        aged_dir="data/processed/aged",
        image_size=256,
        channels=1,
        num_workers=0,
        augment_train=False,
        epochs=1,
        batch_size=1,
        learning_rate=0.0002,
        beta1=0.5,
        beta2=0.999,
        lambda_cycle=10.0,
        lambda_identity=5.0,
        checkpoint_interval=1,
        sample_interval=99,
        generator_arch="unet",
        discriminator_arch="patchgan",
        normalization="instance",
        ngf=8,
        ndf=8,
        output_dir="experiments/inf_test",
        save_samples=False,
        save_checkpoints=True,
    )
    run_training(cfg_path, cwd=tmp_path, settings_override=settings)

    checkpoint = tmp_path / "experiments" / "inf_test" / "checkpoints" / "latest.pt"
    input_dir = tmp_path / "data" / "processed" / "young" / "train"
    output_dir = tmp_path / "out" / "young_to_aged"
    count = translate_folder(
        checkpoint=checkpoint,
        input_dir=input_dir,
        output_dir=output_dir,
        direction="young_to_aged",
        device="cpu",
        batch_size=1,
    )
    assert count == len(list(input_dir.glob("*.png")))
    assert list(output_dir.glob("*.png"))
