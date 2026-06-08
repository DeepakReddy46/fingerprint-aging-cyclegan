"""Approximate minutiae-style ridge ending / bifurcation analysis.

Uses OpenCV preprocessing and a crossing-number (CN) rule on a skeletonized
ridge map. Results are for **research comparison only**, not certified
biometric minutiae extraction.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from fingerprint_aging.evaluation.common import ImagePair, load_grayscale_uint8, resize_to_match

METHOD_NOTE = (
    "Approximate CN-based minutiae on skeletonized ridges (OpenCV + scikit-image). "
    "Not equivalent to a certified biometric SDK."
)


@dataclass(frozen=True)
class MinutiaePoint:
    y: int
    x: int
    kind: str  # "ending" | "bifurcation"


@dataclass(frozen=True)
class MinutiaeMetrics:
    image_id: str
    ridge_endings_original: int
    bifurcations_original: int
    ridge_endings_companion: int
    bifurcations_companion: int
    minutiae_density_original: float
    minutiae_density_companion: float
    mean_nearest_neighbor_distance: float


def _binarize_ridges(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return closed


def _skeleton_bool(binary: np.ndarray) -> np.ndarray:
    ridges = binary > 0
    skel = skeletonize(ridges)
    return skel.astype(bool)


def _crossing_number(neighbors: np.ndarray) -> int:
    """CN value from an 8-neighborhood (clockwise, excluding center)."""
    seq = neighbors.astype(int).tolist()
    seq.append(seq[0])
    return int(sum(abs(seq[i + 1] - seq[i]) for i in range(8)) // 2)


def extract_minutiae(skeleton: np.ndarray) -> list[MinutiaePoint]:
    """Detect ridge endings (CN=1) and bifurcations (CN=3) on a skeleton."""
    h, w = skeleton.shape
    points: list[MinutiaePoint] = []
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if not skeleton[y, x]:
                continue
            patch = skeleton[y - 1 : y + 2, x - 1 : x + 2]
            neighbors = np.array(
                [
                    patch[0, 1],
                    patch[0, 2],
                    patch[1, 2],
                    patch[2, 2],
                    patch[2, 1],
                    patch[2, 0],
                    patch[1, 0],
                    patch[0, 0],
                ],
                dtype=bool,
            )
            cn = _crossing_number(neighbors)
            if cn == 1:
                points.append(MinutiaePoint(y=y, x=x, kind="ending"))
            elif cn == 3:
                points.append(MinutiaePoint(y=y, x=x, kind="bifurcation"))
    return points


def _density(points: list[MinutiaePoint], shape: tuple[int, int]) -> float:
    pixels = max(1, shape[0] * shape[1])
    return len(points) / pixels * 10_000.0


def _mean_nearest_neighbor(
    pts_a: list[MinutiaePoint],
    pts_b: list[MinutiaePoint],
) -> float:
    if not pts_a or not pts_b:
        return float("nan")
    coords_b = np.array([(p.y, p.x) for p in pts_b], dtype=np.float32)
    distances: list[float] = []
    for p in pts_a:
        d = np.sqrt(((coords_b[:, 0] - p.y) ** 2) + ((coords_b[:, 1] - p.x) ** 2))
        distances.append(float(d.min()))
    return float(np.mean(distances))


def evaluate_minutiae_arrays(
    original: np.ndarray,
    companion: np.ndarray,
    *,
    image_id: str = "",
) -> MinutiaeMetrics:
    companion = resize_to_match(original, companion)
    skel_a = _skeleton_bool(_binarize_ridges(original))
    skel_b = _skeleton_bool(_binarize_ridges(companion))
    pts_a = extract_minutiae(skel_a)
    pts_b = extract_minutiae(skel_b)
    endings_a = sum(1 for p in pts_a if p.kind == "ending")
    bif_a = sum(1 for p in pts_a if p.kind == "bifurcation")
    endings_b = sum(1 for p in pts_b if p.kind == "ending")
    bif_b = sum(1 for p in pts_b if p.kind == "bifurcation")
    return MinutiaeMetrics(
        image_id=image_id,
        ridge_endings_original=endings_a,
        bifurcations_original=bif_a,
        ridge_endings_companion=endings_b,
        bifurcations_companion=bif_b,
        minutiae_density_original=_density(pts_a, original.shape),
        minutiae_density_companion=_density(pts_b, companion.shape),
        mean_nearest_neighbor_distance=_mean_nearest_neighbor(pts_a, pts_b),
    )


def evaluate_minutiae_pair(pair: ImagePair) -> MinutiaeMetrics:
    original = load_grayscale_uint8(pair.original)
    companion = load_grayscale_uint8(pair.companion)
    return evaluate_minutiae_arrays(original, companion, image_id=pair.image_id)


def write_minutiae_csv(rows: list[MinutiaeMetrics], path: Path, *, method_note: str = METHOD_NOTE) -> None:
    fieldnames = [
        "image_id",
        "ridge_endings_original",
        "bifurcations_original",
        "ridge_endings_companion",
        "bifurcations_companion",
        "minutiae_density_original",
        "minutiae_density_companion",
        "mean_nearest_neighbor_distance",
        "method_note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "image_id": row.image_id,
                    "ridge_endings_original": row.ridge_endings_original,
                    "bifurcations_original": row.bifurcations_original,
                    "ridge_endings_companion": row.ridge_endings_companion,
                    "bifurcations_companion": row.bifurcations_companion,
                    "minutiae_density_original": f"{row.minutiae_density_original:.6f}",
                    "minutiae_density_companion": f"{row.minutiae_density_companion:.6f}",
                    "mean_nearest_neighbor_distance": (
                        "" if np.isnan(row.mean_nearest_neighbor_distance) else f"{row.mean_nearest_neighbor_distance:.4f}"
                    ),
                    "method_note": method_note,
                }
            )
