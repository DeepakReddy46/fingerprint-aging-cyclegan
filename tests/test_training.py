"""Training loop smoke test on a tiny synthetic dataset."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import yaml
from PIL import Image

from fingerprint_aging.data.preprocess import run_dataset_preparation
from fingerprint_aging.training.train_cyclegan import run_training
from fingerprint_aging.utils.config import DatasetSettings, TrainSettings


def _write_png(path: Path, size: int = 256, gray: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (size, size), gray).save(path)


def _prepare_tiny_processed(tmp_path: Path) -> None:
    raw_y = tmp_path / "data" / "raw" / "young"
    raw_a = tmp_path / "data" / "raw" / "aged"
    for i in range(4):
        _write_png(raw_y / f"y_{i}.png", gray=30 + i * 10)
        _write_png(raw_a / f"a_{i}.png", gray=180 - i * 10)
    settings = DatasetSettings(
        root_dir="data/processed",
        young_dir="data/processed/young",
        aged_dir="data/processed/aged",
        raw_young_dir="data/raw/young",
        raw_aged_dir="data/raw/aged",
        image_size=256,
        channels=1,
        num_workers=0,
        train_ratio=0.75,
        val_ratio=0.0,
        seed=1,
        augment_train=False,
        extensions=(".png",),
    )
    run_dataset_preparation(settings, cwd=tmp_path)


def _train_settings(tmp_path: Path) -> TrainSettings:
    return TrainSettings(
        project_name="test-run",
        seed=1,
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
        sample_interval=1,
        generator_arch="unet",
        discriminator_arch="patchgan",
        normalization="instance",
        ngf=8,
        ndf=8,
        output_dir="experiments/test_run",
        save_samples=True,
        save_checkpoints=True,
    )


def test_training_one_epoch_logs_checkpoints_and_samples(tmp_path: Path) -> None:
    _prepare_tiny_processed(tmp_path)
    cfg = {
        "project": {"name": "test-run", "seed": 1, "device": "cpu"},
        "data": {
            "young_dir": "data/processed/young",
            "aged_dir": "data/processed/aged",
            "image_size": 256,
            "channels": 1,
            "num_workers": 0,
        },
        "training": {
            "epochs": 1,
            "batch_size": 1,
            "learning_rate": 0.0002,
            "beta1": 0.5,
            "beta2": 0.999,
            "lambda_cycle": 10.0,
            "lambda_identity": 5.0,
            "checkpoint_interval": 1,
            "sample_interval": 1,
        },
        "model": {
            "generator": "unet",
            "discriminator": "patchgan",
            "normalization": "instance_norm",
            "ngf": 8,
            "ndf": 8,
        },
        "logging": {
            "output_dir": "experiments/test_run",
            "save_samples": True,
            "save_checkpoints": True,
        },
    }
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    settings = replace(_train_settings(tmp_path), output_dir="experiments/test_run")
    run_training(cfg_path, cwd=tmp_path, settings_override=settings)

    out = tmp_path / "experiments" / "test_run"
    assert (out / "logs" / "losses.csv").is_file()
    assert (out / "checkpoints" / "latest.pt").is_file()
    assert (out / "checkpoints" / "epoch_0001.pt").is_file()
    assert (out / "samples" / "epoch_0001.png").is_file()
    assert (out / "config.yaml").is_file()

    losses_text = (out / "logs" / "losses.csv").read_text(encoding="utf-8")
    assert "loss_g" in losses_text
    assert losses_text.count("\n") >= 2
