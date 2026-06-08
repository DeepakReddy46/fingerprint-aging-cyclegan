"""End-to-end evaluation pipeline on synthetic folders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from fingerprint_aging.evaluation.report_metrics import run_evaluation
from fingerprint_aging.utils.config import EvaluationSettings


def _save_gray(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def test_run_evaluation_writes_csvs_and_figures(tmp_path: Path) -> None:
    original_dir = tmp_path / "original"
    generated_dir = tmp_path / "generated"
    metrics_dir = tmp_path / "metrics"
    for i in range(3):
        base = np.random.randint(40, 200, (128, 128), dtype=np.uint8)
        _save_gray(original_dir / f"img_{i:02d}.png", base)
        noise = np.clip(base.astype(np.int16) + np.random.randint(-8, 9, base.shape), 0, 255)
        _save_gray(generated_dir / f"img_{i:02d}.png", noise.astype(np.uint8))

    settings = EvaluationSettings(
        ssim_data_range=255.0,
        sift_max_features=200,
        sift_match_ratio_threshold=0.75,
        minutiae_note="test",
        metrics_dir=str(metrics_dir),
        figures_dir=str(tmp_path / "figures"),
    )
    reports = run_evaluation(
        original_dir=original_dir,
        generated_dir=generated_dir,
        output_dir=metrics_dir,
        settings=settings,
    )
    assert len(reports) == 1
    report = reports[0]
    assert report.ssim_csv.is_file()
    assert report.sift_csv.is_file()
    assert report.minutiae_csv.is_file()
    assert report.summary_json.is_file()
    assert report.comparison_figure is not None and report.comparison_figure.is_file()
    assert report.sift_figure is not None and report.sift_figure.is_file()
