"""Identity mapping loss for same-domain passes."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def identity_loss(
    original: torch.Tensor,
    same_domain_output: torch.Tensor,
    *,
    lambda_identity: float = 5.0,
) -> torch.Tensor:
    """
    Penalize generators that change images when the input is already in the target domain.

    ``lambda_identity * mean(|original - same_domain_output|)``.
    """
    return lambda_identity * F.l1_loss(original, same_domain_output)
