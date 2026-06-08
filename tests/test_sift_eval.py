"""SIFT evaluation tests."""

from __future__ import annotations

import numpy as np

from fingerprint_aging.evaluation.sift_eval import evaluate_sift_arrays


def test_sift_handles_blank_image_without_error() -> None:
    blank = np.full((128, 128), 128, dtype=np.uint8)
    metrics = evaluate_sift_arrays(blank, blank, image_id="blank")
    assert metrics.keypoints_original >= 0
    assert metrics.keypoints_companion >= 0
    assert metrics.good_matches == 0
    assert metrics.match_ratio == 0.0
