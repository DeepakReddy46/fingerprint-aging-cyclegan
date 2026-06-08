"""SIFT keypoint matching evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from fingerprint_aging.evaluation.common import ImagePair, load_grayscale_uint8, resize_to_match


@dataclass(frozen=True)
class SiftMetrics:
    image_id: str
    keypoints_original: int
    keypoints_companion: int
    good_matches: int
    match_ratio: float


def _create_sift(max_features: int) -> cv2.SIFT:
    return cv2.SIFT_create(nfeatures=max_features)


def evaluate_sift_arrays(
    original: np.ndarray,
    companion: np.ndarray,
    *,
    image_id: str = "",
    max_features: int = 500,
    match_ratio_threshold: float = 0.75,
) -> SiftMetrics:
    """Compute SIFT match statistics; returns zeros when keypoints are missing."""
    companion = resize_to_match(original, companion)
    sift = _create_sift(max_features)
    kp1, des1 = sift.detectAndCompute(original, None)
    kp2, des2 = sift.detectAndCompute(companion, None)
    n1 = len(kp1)
    n2 = len(kp2)
    if des1 is None or des2 is None or n1 == 0 or n2 == 0:
        return SiftMetrics(
            image_id=image_id,
            keypoints_original=n1,
            keypoints_companion=n2,
            good_matches=0,
            match_ratio=0.0,
        )

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(des1, des2, k=2)
    good: list[cv2.DMatch] = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < match_ratio_threshold * n.distance:
            good.append(m)
    denom = max(1, min(n1, n2))
    return SiftMetrics(
        image_id=image_id,
        keypoints_original=n1,
        keypoints_companion=n2,
        good_matches=len(good),
        match_ratio=len(good) / denom,
    )


def evaluate_sift_pair(
    pair: ImagePair,
    *,
    max_features: int = 500,
    match_ratio_threshold: float = 0.75,
) -> SiftMetrics:
    original = load_grayscale_uint8(pair.original)
    companion = load_grayscale_uint8(pair.companion)
    return evaluate_sift_arrays(
        original,
        companion,
        image_id=pair.image_id,
        max_features=max_features,
        match_ratio_threshold=match_ratio_threshold,
    )


def save_sift_match_figure(
    pair: ImagePair,
    path: Path,
    *,
    max_features: int = 500,
    match_ratio_threshold: float = 0.75,
    max_draw_matches: int = 40,
) -> None:
    """Save a Lowe-ratio SIFT match visualization for one image pair."""
    original = load_grayscale_uint8(pair.original)
    companion = resize_to_match(original, load_grayscale_uint8(pair.companion))
    sift = _create_sift(max_features)
    kp1, des1 = sift.detectAndCompute(original, None)
    kp2, des2 = sift.detectAndCompute(companion, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    if des1 is None or des2 is None or not kp1 or not kp2:
        blank = np.zeros((max(original.shape[0], 64), max(original.shape[1] * 2, 128)), dtype=np.uint8)
        cv2.putText(
            blank,
            "No SIFT keypoints",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            255,
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(path), blank)
        return

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(des1, des2, k=2)
    good: list[cv2.DMatch] = []
    for m_n in knn:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < match_ratio_threshold * n.distance:
            good.append(m)
    good = sorted(good, key=lambda m: m.distance)[:max_draw_matches]
    vis = cv2.drawMatches(
        original,
        kp1,
        companion,
        kp2,
        good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(str(path), vis)


def write_sift_csv(rows: list[SiftMetrics], path: Path) -> None:
    fieldnames = [
        "image_id",
        "keypoints_original",
        "keypoints_companion",
        "good_matches",
        "match_ratio",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "image_id": row.image_id,
                    "keypoints_original": row.keypoints_original,
                    "keypoints_companion": row.keypoints_companion,
                    "good_matches": row.good_matches,
                    "match_ratio": f"{row.match_ratio:.6f}",
                }
            )
