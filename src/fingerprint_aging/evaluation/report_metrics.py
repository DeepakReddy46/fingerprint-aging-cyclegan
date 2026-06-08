"""Orchestrate SSIM, SIFT, and minutiae evaluation across image folders."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from fingerprint_aging.evaluation.common import ImagePair, pair_images_by_stem
from fingerprint_aging.evaluation.minutiae_eval import (
    METHOD_NOTE,
    evaluate_minutiae_pair,
    write_minutiae_csv,
)
from fingerprint_aging.evaluation.sift_eval import (
    evaluate_sift_pair,
    save_sift_match_figure,
    write_sift_csv,
)
from fingerprint_aging.evaluation.ssim_eval import (
    evaluate_ssim_pairs,
    summarize_ssim,
    write_ssim_csv,
)
from fingerprint_aging.utils.config import EvaluationSettings
from fingerprint_aging.visualization.compare_translations import save_comparison_figure

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    comparison: str
    num_pairs: int
    mean_ssim: float
    ssim_csv: Path
    sift_csv: Path
    minutiae_csv: Path
    summary_json: Path
    comparison_figure: Path | None
    sift_figure: Path | None


def _evaluate_pair_set(
    pairs: list[ImagePair],
    *,
    settings: EvaluationSettings,
    metrics_dir: Path,
    figures_dir: Path,
    comparison_label: str,
    save_figures: bool,
) -> EvaluationReport:
    ssim_rows = evaluate_ssim_pairs(
        pairs,
        data_range=settings.ssim_data_range * 255.0
        if settings.ssim_data_range <= 1.0
        else settings.ssim_data_range,
    )
    sift_rows = [
        evaluate_sift_pair(
            p,
            max_features=settings.sift_max_features,
            match_ratio_threshold=settings.sift_match_ratio_threshold,
        )
        for p in pairs
    ]
    minutiae_rows = [evaluate_minutiae_pair(p) for p in pairs]

    tag = comparison_label.replace(" ", "_")
    ssim_csv = metrics_dir / f"ssim_{tag}.csv"
    sift_csv = metrics_dir / f"sift_{tag}.csv"
    minutiae_csv = metrics_dir / f"minutiae_{tag}.csv"
    write_ssim_csv(ssim_rows, ssim_csv)
    write_sift_csv(sift_rows, sift_csv)
    note = settings.minutiae_note.strip() or METHOD_NOTE
    write_minutiae_csv(minutiae_rows, minutiae_csv, method_note=note)

    comparison_figure = None
    sift_figure = None
    if save_figures and pairs:
        comparison_figure = figures_dir / f"comparison_{tag}.png"
        save_comparison_figure(pairs[0], comparison_figure, title=comparison_label)
        sift_figure = figures_dir / f"sift_matches_{tag}.png"
        save_sift_match_figure(
            pairs[0],
            sift_figure,
            max_features=settings.sift_max_features,
            match_ratio_threshold=settings.sift_match_ratio_threshold,
        )

    summary = {
        "comparison": comparison_label,
        "num_pairs": len(pairs),
        "mean_ssim": summarize_ssim(ssim_rows),
        "mean_match_ratio": float(
            sum(r.match_ratio for r in sift_rows) / max(1, len(sift_rows))
        ),
        "ssim_csv": str(ssim_csv),
        "sift_csv": str(sift_csv),
        "minutiae_csv": str(minutiae_csv),
        "minutiae_method_note": note,
    }
    summary_json = metrics_dir / f"summary_{tag}.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return EvaluationReport(
        comparison=comparison_label,
        num_pairs=len(pairs),
        mean_ssim=summary["mean_ssim"],
        ssim_csv=ssim_csv,
        sift_csv=sift_csv,
        minutiae_csv=minutiae_csv,
        summary_json=summary_json,
        comparison_figure=comparison_figure,
        sift_figure=sift_figure,
    )


def run_evaluation(
    *,
    original_dir: Path,
    generated_dir: Path,
    output_dir: Path,
    settings: EvaluationSettings,
    reconstructed_dir: Path | None = None,
    comparison_label: str = "original_vs_generated",
    save_figures: bool = True,
) -> list[EvaluationReport]:
    """
    Compare ``original_dir`` to ``generated_dir`` and optionally to
    ``reconstructed_dir`` (cycle-consistency path).
    """
    metrics_dir = output_dir
    figures_dir = Path(settings.figures_dir)
    if not figures_dir.is_absolute():
        figures_dir = output_dir.parent / figures_dir
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    reports: list[EvaluationReport] = []
    gen_pairs = pair_images_by_stem(original_dir, generated_dir)
    reports.append(
        _evaluate_pair_set(
            gen_pairs,
            settings=settings,
            metrics_dir=metrics_dir,
            figures_dir=figures_dir,
            comparison_label=comparison_label,
            save_figures=save_figures,
        )
    )
    logger.info(
        "Evaluated %s pairs (%s) | mean SSIM=%.4f",
        len(gen_pairs),
        comparison_label,
        reports[-1].mean_ssim,
    )

    if reconstructed_dir is not None:
        recon_pairs = pair_images_by_stem(original_dir, reconstructed_dir)
        reports.append(
            _evaluate_pair_set(
                recon_pairs,
                settings=settings,
                metrics_dir=metrics_dir,
                figures_dir=figures_dir,
                comparison_label="original_vs_reconstructed",
                save_figures=save_figures,
            )
        )
        logger.info(
            "Evaluated %s pairs (original_vs_reconstructed) | mean SSIM=%.4f",
            len(recon_pairs),
            reports[-1].mean_ssim,
        )

    return reports
