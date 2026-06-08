"""Tests for deterministic splitting."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from fingerprint_aging.data.split_data import split_paths


def test_split_paths_counts_and_determinism() -> None:
    paths = [Path(str(i)) for i in range(20)]
    rng1 = random.Random(123)
    rng2 = random.Random(123)
    a = split_paths(paths, train_ratio=0.85, val_ratio=0.10, rng=rng1)
    b = split_paths(paths, train_ratio=0.85, val_ratio=0.10, rng=rng2)
    assert a == b
    assert len(a[0]) + len(a[1]) + len(a[2]) == 20


def test_split_paths_empty() -> None:
    rng = random.Random(0)
    assert split_paths([], train_ratio=0.8, val_ratio=0.1, rng=rng) == ([], [], [])


def test_split_paths_invalid_ratio_raises() -> None:
    rng = random.Random(0)
    with pytest.raises(ValueError):
        split_paths([Path("a")], train_ratio=0.5, val_ratio=0.6, rng=rng)
