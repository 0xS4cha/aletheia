from __future__ import annotations

from dataclasses import dataclass

from monai.losses import DiceCELoss
from monai.networks.nets import UNet


@dataclass(slots=True)
class UNetConfig:
    in_channels: int = 4
    out_channels: int = 3
    channels: tuple[int, ...] = (16, 32, 64, 128, 256)
    strides: tuple[int, ...] = (2, 2, 2, 2)
    num_res_units: int = 2


@dataclass(slots=True)
class LossConfig:
    sigmoid: bool = True
    softmax: bool = False


def create_unet_3d(config: UNetConfig | None = None) -> UNet:
    if config is None:
        config = UNetConfig()

    return UNet(
        spatial_dims=3,
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        channels=config.channels,
        strides=config.strides,
        num_res_units=config.num_res_units,
    )


def create_loss(config: LossConfig | None = None) -> DiceCELoss:
    if config is None:
        config = LossConfig()

    return DiceCELoss(
        sigmoid=config.sigmoid,
        softmax=config.softmax,
    )
