from __future__ import annotations

from typing import Any

from monai.losses import DiceCELoss
from monai.networks.nets import UNet


def create_unet_3d(config: dict[str, Any]) -> UNet:
    return UNet(
        spatial_dims=3,
        in_channels=int(config["in_channels"]),
        out_channels=int(config["out_channels"]),
        channels=tuple(config["channels"]),
        strides=tuple(config["strides"]),
        num_res_units=int(config["num_res_units"]),
    )


def create_loss() -> DiceCELoss:
    return DiceCELoss(sigmoid=True)
