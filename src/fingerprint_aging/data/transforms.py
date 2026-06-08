"""Torchvision transforms mapping images to tensors in [-1, 1]."""

from __future__ import annotations

import torch
from torchvision import transforms


def build_eval_transforms(*, image_size: int, channels: int) -> transforms.Compose:
    """Deterministic resize + scale to [-1, 1] (evaluation / val / test)."""
    return _compose_transforms(image_size=image_size, channels=channels, augment=False)


def build_train_transforms(
    *,
    image_size: int,
    channels: int,
    augment: bool,
) -> transforms.Compose:
    """Training transforms with optional light geometric jitter on PIL images."""
    return _compose_transforms(image_size=image_size, channels=channels, augment=augment)


def _compose_transforms(*, image_size: int, channels: int, augment: bool) -> transforms.Compose:
    tlist: list = [
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
    ]
    if augment:
        tlist.append(
            transforms.RandomAffine(
                degrees=2,
                translate=(0.02, 0.02),
                fill=255 if channels == 1 else (255, 255, 255),
            )
        )
    tlist.append(transforms.ToTensor())
    if channels == 1:
        tlist.append(transforms.Normalize((0.5,), (0.5,)))
    elif channels == 3:
        tlist.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    else:
        msg = f"channels must be 1 or 3, got {channels}"
        raise ValueError(msg)
    return transforms.Compose(tlist)


def assert_tensor_normalized_range(tensor: torch.Tensor, *, atol: float = 1e-3) -> None:
    """Debug helper: assert values lie in approximately [-1, 1]."""
    if tensor.min() < -1.0 - atol or tensor.max() > 1.0 + atol:
        msg = f"Expected tensor in [-1, 1], got min={tensor.min():.4f} max={tensor.max():.4f}"
        raise ValueError(msg)
