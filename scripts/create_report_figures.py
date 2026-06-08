"""CLI: build summary figures from evaluation CSV outputs."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from fingerprint_aging.utils.logging import setup_logging


def _read_ssim_scores(csv_path: Path) -> list[float]:
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [float(row["ssim"]) for row in reader if row.get("ssim")]


def _plot_ssim_distribution(scores: list[float], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(scores, bins=min(20, max(5, len(scores))), edgecolor="black", alpha=0.75)
    ax.set_xlabel("SSIM")
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create SSIM distribution figures from metrics CSVs.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    setup_logging()

    metrics_dir = args.metrics_dir.resolve()
    figures_dir = args.figures_dir.resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)

    found = False
    for csv_path in sorted(metrics_dir.glob("ssim_*.csv")):
        scores = _read_ssim_scores(csv_path)
        if not scores:
            continue
        out = figures_dir / f"ssim_distribution_{csv_path.stem.replace('ssim_', '')}.png"
        _plot_ssim_distribution(scores, out, title=f"SSIM distribution ({csv_path.stem})")
        logging.info("Wrote %s", out)
        found = True

    if not found:
        logging.error("No SSIM CSV files found under %s", metrics_dir)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
