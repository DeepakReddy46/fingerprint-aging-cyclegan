"""Orchestrate a CycleGAN training run from YAML configuration."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import yaml

from fingerprint_aging.training.trainer import CycleGANTrainer
from fingerprint_aging.utils.config import TrainSettings, load_train_settings

logger = logging.getLogger(__name__)


def _snapshot_config(config_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / "config.yaml"
    shutil.copy2(config_path, dest)
    logger.info("Saved config snapshot: %s", dest)


def run_training(
    config_path: Path | str,
    *,
    cwd: Path | None = None,
    settings_override: TrainSettings | None = None,
) -> CycleGANTrainer:
    """
    Load settings, snapshot config into the experiment folder, and train.

    ``settings_override`` is intended for tests (e.g. smaller ``ngf`` / ``epochs``).
    """
    base = cwd or Path.cwd()
    cfg_path = Path(config_path)
    settings = settings_override or load_train_settings(cfg_path)
    out = (base / settings.output_dir).resolve()
    _snapshot_config(cfg_path.resolve(), out)
    trainer = CycleGANTrainer(settings, cwd=base)
    trainer.train()
    return trainer


def write_minimal_train_config(path: Path, mapping: dict) -> None:
    """Helper for tests to materialize a temporary training config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
