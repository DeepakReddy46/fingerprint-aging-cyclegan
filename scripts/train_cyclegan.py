"""CLI: train CycleGAN from YAML configuration."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fingerprint_aging.training.train_cyclegan import run_training
from fingerprint_aging.utils.logging import setup_logging


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the CycleGAN fingerprint aging model.")
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train_cyclegan.yaml"),
        help="Training YAML (project, data, training, model, logging blocks).",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    setup_logging()
    try:
        run_training(args.config)
    except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
        logging.error("Training failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
