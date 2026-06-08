"""Deterministic train / validation / test splits for file lists."""

from __future__ import annotations

import random
from math import floor
from pathlib import Path


def split_paths(
    paths: list[Path],
    *,
    train_ratio: float,
    val_ratio: float,
    rng: random.Random,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Shuffle copies of `paths` and partition into train, val, test."""
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
        msg = "Require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1"
        raise ValueError(msg)
    if not paths:
        return [], [], []

    items = list(paths)
    rng.shuffle(items)
    n = len(items)
    n_train = max(1, floor(n * train_ratio)) if n > 1 else n
    if n_train >= n:
        n_train = n - 1 if n > 1 else n
    n_val = min(floor(n * val_ratio), max(0, n - n_train - 1))
    n_test = n - n_train - n_val

    train = items[:n_train]
    val = items[n_train : n_train + n_val]
    test = items[n_train + n_val :]
    assert len(train) + len(val) + len(test) == n
    return train, val, test
