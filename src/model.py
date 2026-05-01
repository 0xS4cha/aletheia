from monai.losses import DiceCELoss
from monai.networks.nets import UNet


def create_unet_3d(in_channels: int = 4, out_channels: int = 3) -> UNet:
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )


def create_loss() -> DiceCELoss:
    return DiceCELoss(sigmoid=True)