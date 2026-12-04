from __future__ import annotations

from typing import Any

from monai.transforms import (
    Compose,
    ConvertToMultiChannelBasedOnBratsClassesd,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    Spacingd,
)

PAIR = ["image", "label"]


def _spatial(config: dict[str, Any], keys: list[str]) -> list[MapTransform]:
    modes = ("bilinear", "nearest")[: len(keys)]
    return [
        Orientationd(keys=keys, axcodes=config["axcodes"], labels=None),
        Spacingd(keys=keys, pixdim=tuple(config["pixdim"]), mode=modes),
    ]


def _load_pair(config: dict[str, Any]) -> list[MapTransform]:
    return [
        LoadImaged(keys=PAIR),
        EnsureChannelFirstd(keys="image"),
        ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
        *_spatial(config, PAIR),
        CropForegroundd(keys=PAIR, source_key="image"),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]


def train_transforms(preprocess: dict[str, Any], train: dict[str, Any]) -> Compose:
    return Compose(
        [
            *_load_pair(preprocess),
            RandCropByPosNegLabeld(
                keys=PAIR,
                label_key="label",
                spatial_size=tuple(train["patch_size"]),
                pos=1,
                neg=1,
                num_samples=int(train["num_samples"]),
                image_key="image",
                image_threshold=0,
            ),
            *(RandFlipd(keys=PAIR, spatial_axis=axis, prob=0.5) for axis in range(3)),
            RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
            EnsureTyped(keys=PAIR),
        ]
    )


def val_transforms(preprocess: dict[str, Any]) -> Compose:
    return Compose([*_load_pair(preprocess), EnsureTyped(keys=PAIR)])


def predict_transforms(preprocess: dict[str, Any]) -> Compose:
    return Compose(
        [
            LoadImaged(keys="image"),
            EnsureChannelFirstd(keys="image"),
            *_spatial(preprocess, ["image"]),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            EnsureTyped(keys="image"),
        ]
    )
