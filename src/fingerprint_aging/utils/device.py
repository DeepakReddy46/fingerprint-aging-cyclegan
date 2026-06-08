"""Torch device selection."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> torch.device:
    """Return ``cuda`` when requested and available, otherwise ``cpu``."""
    req = requested.strip().lower()
    if req == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but not available; using CPU.")
        return torch.device("cpu")
    if req == "cpu":
        return torch.device("cpu")
    return torch.device(requested)
