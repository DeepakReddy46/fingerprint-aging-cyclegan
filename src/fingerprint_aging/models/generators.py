"""U-Net generator for image-to-image translation (CycleGAN-style)."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

NormType = Literal["instance", "batch", "none"]


def _norm_layer(norm: NormType, channels: int) -> nn.Module:
    if norm == "instance":
        return nn.InstanceNorm2d(channels, affine=False, track_running_stats=False)
    if norm == "batch":
        return nn.BatchNorm2d(channels)
    return nn.Identity()


def _init_weights(module: nn.Module) -> None:
    classname = module.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1 or classname.find("InstanceNorm") != -1:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)


class DownBlock(nn.Module):
    """Stride-2 convolution, optional normalization, LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        norm: NormType,
        use_bias: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            ),
        ]
        if norm != "none":
            layers.append(_norm_layer(norm, out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Stride-2 transposed convolution, optional normalization, ReLU, optional dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        norm: NormType,
        use_bias: bool,
        dropout: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            ),
        ]
        if norm != "none":
            layers.append(_norm_layer(norm, out_channels))
        layers.append(nn.ReLU(inplace=True))
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetGenerator(nn.Module):
    """
    ResNet-style U-Net generator with skip connections.

    Maps an input image in ``[-1, 1]`` to an output in ``[-1, 1]`` (``tanh``).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        ngf: int = 64,
        norm: NormType = "instance",
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            msg = "in_channels and out_channels must be positive"
            raise ValueError(msg)

        use_bias = norm == "none"
        self.down_stack = nn.ModuleList(
            [
                DownBlock(in_channels, ngf, norm="none", use_bias=True),
                DownBlock(ngf, ngf * 2, norm=norm, use_bias=use_bias),
                DownBlock(ngf * 2, ngf * 4, norm=norm, use_bias=use_bias),
                DownBlock(ngf * 4, ngf * 8, norm=norm, use_bias=use_bias),
                DownBlock(ngf * 8, ngf * 8, norm=norm, use_bias=use_bias),
                DownBlock(ngf * 8, ngf * 8, norm=norm, use_bias=use_bias),
                DownBlock(ngf * 8, ngf * 8, norm=norm, use_bias=use_bias),
                # Bottleneck at 1×1: skip norm (InstanceNorm requires >1 spatial element).
                DownBlock(ngf * 8, ngf * 8, norm="none", use_bias=True),
            ]
        )
        self.up_stack = nn.ModuleList(
            [
                UpBlock(ngf * 8, ngf * 8, norm=norm, use_bias=use_bias, dropout=True),
                UpBlock(ngf * 16, ngf * 8, norm=norm, use_bias=use_bias, dropout=True),
                UpBlock(ngf * 16, ngf * 8, norm=norm, use_bias=use_bias, dropout=True),
                UpBlock(ngf * 16, ngf * 8, norm=norm, use_bias=use_bias, dropout=False),
                UpBlock(ngf * 16, ngf * 4, norm=norm, use_bias=use_bias, dropout=False),
                UpBlock(ngf * 8, ngf * 2, norm=norm, use_bias=use_bias, dropout=False),
                UpBlock(ngf * 4, ngf, norm=norm, use_bias=use_bias, dropout=False),
            ]
        )
        self.final = nn.Sequential(
            nn.ConvTranspose2d(
                ngf * 2,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.Tanh(),
        )
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h = x
        for down in self.down_stack:
            h = down(h)
            skips.append(h)
        h = skips[-1]
        for up, skip in zip(self.up_stack, reversed(skips[:-1])):
            h = up(h)
            h = torch.cat([h, skip], dim=1)
        return self.final(h)


def build_generator(
    *,
    in_channels: int = 1,
    out_channels: int = 1,
    ngf: int = 64,
    norm: NormType = "instance",
    arch: str = "unet",
) -> nn.Module:
    """Factory for generator architectures."""
    if arch != "unet":
        msg = f"Unsupported generator arch: {arch}"
        raise ValueError(msg)
    return UNetGenerator(
        in_channels=in_channels,
        out_channels=out_channels,
        ngf=ngf,
        norm=norm,
    )
