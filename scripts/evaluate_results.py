"""CLI: evaluate generated outputs against originals."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fingerprint_aging.evaluation.report_metrics import run_evaluation
from fingerprint_aging.utils.config import load_evaluation_settings
from fingerprint_aging.utils.logging import setup_logging


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute SSIM, SIFT, and minutiae-style metrics.")
    p.add_argument("--config", type=Path, default=Path("configs/evaluation.yaml"))
    p.add_argument("--original-dir", type=Path, required=True)
    p.add_argument("--generated-dir", type=Path, required=True)
    p.add_argument("--reconstructed-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    setup_logging()
    try:
        settings = load_evaluation_settings(args.config)
        output_dir = args.output_dir or Path(settings.metrics_dir)
        run_evaluation(
            original_dir=args.original_dir.resolve(),
            generated_dir=args.generated_dir.resolve(),
            output_dir=output_dir.resolve(),
            settings=settings,
            reconstructed_dir=args.reconstructed_dir.resolve() if args.reconstructed_dir else None,
        )
    except (OSError, ValueError, FileNotFoundError) as exc:
        logging.error("Evaluation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
