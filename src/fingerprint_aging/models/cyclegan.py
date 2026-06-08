"""CycleGAN composition: two generators and two domain discriminators."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from fingerprint_aging.models.discriminators import build_discriminator
from fingerprint_aging.models.generators import NormType, build_generator


@dataclass
class CycleGANOutputs:
    """Intermediate tensors for loss computation and visualization."""

    fake_aged: torch.Tensor
    fake_young: torch.Tensor
    cycle_young: torch.Tensor
    cycle_aged: torch.Tensor
    identity_young: torch.Tensor
    identity_aged: torch.Tensor


class CycleGAN(nn.Module):
    """
    Unpaired domain translation between young and aged fingerprints.

    - ``G_young_to_aged`` (G_YA): young → aged
    - ``G_aged_to_young`` (G_AY): aged → young
    - ``D_aged`` (D_A): discriminates aged-domain realism
    - ``D_young`` (D_Y): discriminates young-domain realism
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        ngf: int = 64,
        ndf: int = 64,
        norm: NormType = "instance",
        generator_arch: str = "unet",
        discriminator_arch: str = "patchgan",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.G_young_to_aged = build_generator(
            in_channels=in_channels,
            out_channels=in_channels,
            ngf=ngf,
            norm=norm,
            arch=generator_arch,
        )
        self.G_aged_to_young = build_generator(
            in_channels=in_channels,
            out_channels=in_channels,
            ngf=ngf,
            norm=norm,
            arch=generator_arch,
        )
        self.D_aged = build_discriminator(
            in_channels=in_channels,
            ndf=ndf,
            norm=norm,
            arch=discriminator_arch,
        )
        self.D_young = build_discriminator(
            in_channels=in_channels,
            ndf=ndf,
            norm=norm,
            arch=discriminator_arch,
        )

    def translate_young_to_aged(self, young: torch.Tensor) -> torch.Tensor:
        return self.G_young_to_aged(young)

    def translate_aged_to_young(self, aged: torch.Tensor) -> torch.Tensor:
        return self.G_aged_to_young(aged)

    def forward(self, young: torch.Tensor, aged: torch.Tensor) -> CycleGANOutputs:
        """
        Run both generators on an unpaired batch and return cycle / identity paths.

        ``young`` and ``aged`` may have different batch sizes (typical for CycleGAN).
        """
        fake_aged = self.G_young_to_aged(young)
        fake_young = self.G_aged_to_young(aged)
        cycle_young = self.G_aged_to_young(fake_aged)
        cycle_aged = self.G_young_to_aged(fake_young)
        identity_young = self.G_aged_to_young(young)
        identity_aged = self.G_young_to_aged(aged)
        return CycleGANOutputs(
            fake_aged=fake_aged,
            fake_young=fake_young,
            cycle_young=cycle_young,
            cycle_aged=cycle_aged,
            identity_young=identity_young,
            identity_aged=identity_aged,
        )
