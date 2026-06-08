"""PatchGAN discriminator (Markovian patch classifier)."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from fingerprint_aging.models.generators import NormType, _init_weights, _norm_layer

DiscArch = Literal["patchgan"]


class PatchGANDiscriminator(nn.Module):
    """
    Outputs a grid of patch logits (no sigmoid).

    Use with ``BCEWithLogitsLoss`` for adversarial training.
    """

    def __init__(
        self,
        in_channels: int = 1,
        ndf: int = 64,
        norm: NormType = "instance",
    ) -> None:
        super().__init__()
        if in_channels < 1:
            msg = "in_channels must be positive"
            raise ValueError(msg)

        use_bias = norm == "none"

        def conv(
            ic: int,
            oc: int,
            *,
            stride: int,
            apply_norm: bool,
        ) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Conv2d(ic, oc, kernel_size=4, stride=stride, padding=1, bias=not apply_norm or use_bias),
            ]
            if apply_norm and norm != "none":
                layers.append(_norm_layer(norm, oc))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            conv(in_channels, ndf, stride=2, apply_norm=False),
            conv(ndf, ndf * 2, stride=2, apply_norm=True),
            conv(ndf * 2, ndf * 4, stride=2, apply_norm=True),
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=use_bias),
            *([_norm_layer(norm, ndf * 8)] if norm != "none" else []),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        )
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_discriminator(
    *,
    in_channels: int = 1,
    ndf: int = 64,
    norm: NormType = "instance",
    arch: str = "patchgan",
) -> nn.Module:
    """Factory for discriminator architectures."""
    if arch != "patchgan":
        msg = f"Unsupported discriminator arch: {arch}"
        raise ValueError(msg)
    return PatchGANDiscriminator(in_channels=in_channels, ndf=ndf, norm=norm)
