"""Save qualitative translation grids during training."""

from __future__ import annotations

from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image


def _denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Map ``[-1, 1]`` tensors to ``[0, 1]`` for image export."""
    return torch.clamp((tensor + 1.0) * 0.5, 0.0, 1.0)


def save_translation_grid(
    path: Path,
    *,
    young: torch.Tensor,
    fake_aged: torch.Tensor,
    recon_young: torch.Tensor,
    aged: torch.Tensor,
    fake_young: torch.Tensor,
    recon_aged: torch.Tensor,
    max_images: int = 4,
) -> None:
    """
    Save a 2×N grid:

    row 1: young | fake_aged | recon_young
    row 2: aged  | fake_young | recon_aged
    """
    n = min(max_images, young.size(0), aged.size(0))
    row1 = torch.cat(
        [_denormalize(t[:n].detach().cpu()) for t in (young, fake_aged, recon_young)],
        dim=0,
    )
    row2 = torch.cat(
        [_denormalize(t[:n].detach().cpu()) for t in (aged, fake_young, recon_aged)],
        dim=0,
    )
    grid = make_grid(torch.cat([row1, row2], dim=0), nrow=n, padding=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, path)
