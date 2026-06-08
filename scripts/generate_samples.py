"""CLI: generate translated samples from a trained checkpoint."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fingerprint_aging.inference.batch_translate import translate_folder
from fingerprint_aging.utils.logging import setup_logging


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Translate images using a CycleGAN checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument(
        "--direction",
        type=str,
        choices=["young_to_aged", "aged_to_young"],
        default="young_to_aged",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--image-size", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    setup_logging()
    try:
        translate_folder(
            checkpoint=args.checkpoint,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            direction=args.direction,  # type: ignore[arg-type]
            device=args.device,
            batch_size=args.batch_size,
            image_size=args.image_size,
        )
    except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
        logging.error("Generation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
