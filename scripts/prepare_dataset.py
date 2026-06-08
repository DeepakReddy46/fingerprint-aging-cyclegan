"""CLI: raw young/aged folders → processed train/val/test PNGs + summary JSON."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from fingerprint_aging.data.preprocess import run_dataset_preparation, write_summary_json
from fingerprint_aging.utils.config import load_dataset_settings


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Resize and split fingerprint images into processed train/val/test folders.",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dataset.yaml"),
        help="YAML file with a top-level `data:` block.",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="If set, raw images are read from <raw-dir>/young and <raw-dir>/aged.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, writes processed data under this directory (young/ and aged/ subfolders).",
    )
    p.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override square image size from the config.",
    )
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    try:
        settings = load_dataset_settings(args.config)
    except (OSError, ValueError) as exc:
        logging.error("Failed to load config %s: %s", args.config, exc)
        return 1

    if args.raw_dir is not None:
        young = args.raw_dir / "young"
        aged = args.raw_dir / "aged"
        settings = replace(
            settings,
            raw_young_dir=str(young),
            raw_aged_dir=str(aged),
        )
    if args.output_dir is not None:
        od = args.output_dir
        settings = replace(
            settings,
            root_dir=str(od),
            young_dir=str(od / "young"),
            aged_dir=str(od / "aged"),
        )
    if args.image_size is not None:
        settings = replace(settings, image_size=int(args.image_size))

    cwd = Path.cwd()
    raw_y = (cwd / settings.raw_young_dir).resolve()
    raw_a = (cwd / settings.raw_aged_dir).resolve()
    if not raw_y.is_dir() or not raw_a.is_dir():
        logging.error(
            "Expected raw directories to exist:\n  %s\n  %s",
            raw_y,
            raw_a,
        )
        return 1

    summary = run_dataset_preparation(settings, cwd=cwd)
    summary_path = (cwd / settings.root_dir / "dataset_summary.json").resolve()
    write_summary_json(summary, summary_path)
    logging.info("Wrote summary: %s", summary_path)
    logging.info(
        "young: train=%s val=%s test=%s skipped=%s",
        summary.young.train,
        summary.young.val,
        summary.young.test,
        len(summary.young.skipped),
    )
    logging.info(
        "aged: train=%s val=%s test=%s skipped=%s",
        summary.aged.train,
        summary.aged.val,
        summary.aged.test,
        len(summary.aged.skipped),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
