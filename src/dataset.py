from __future__ import annotations

from pathlib import Path
from typing import Sequence
import re

from monai.apps import download_and_extract
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    ConvertToMultiChannelBasedOnBratsClassesd,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    Spacingd,
)


class DatasetManager:
    task_url = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
    task_archive_name = "Task01_BrainTumour.tar"
    task_folder_name = "Task01_BrainTumour"

    @classmethod
    def download(cls, data_root: str = "data") -> Path:
        output_dir = Path(data_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        archive_path = output_dir / cls.task_archive_name
        download_and_extract(cls.task_url, str(archive_path), str(output_dir))
        return output_dir / cls.task_folder_name

    @classmethod
    def task_path(cls, data_root: str = "data") -> Path:
        return Path(data_root) / cls.task_folder_name

    @staticmethod
    def _build_items(task_dir: Path) -> list[dict[str, str]]:
        image_paths = sorted(
            p for p in (task_dir / "imagesTr").glob("*.nii.gz") if not p.name.startswith("._")
        )
        label_paths = sorted(
            p for p in (task_dir / "labelsTr").glob("*.nii.gz") if not p.name.startswith("._")
        )
        if not image_paths or not label_paths:
            raise ValueError(
                f"Dataset introuvable dans '{task_dir}'. "
                "Lance d'abord la commande `download`."
            )

        modality_pattern = re.compile(r"^(?P<case>.+)_\d{4}\.nii\.gz$")

        case_to_images: dict[str, list[str]] = {}
        for img in image_paths:
            match = modality_pattern.match(img.name)
            case_id = match.group("case") if match else img.name.replace(".nii.gz", "")
            case_to_images.setdefault(case_id, []).append(str(img))
        for case_id in case_to_images:
            case_to_images[case_id].sort()

        case_to_label: dict[str, str] = {
            lbl.name.replace(".nii.gz", ""): str(lbl) for lbl in label_paths
        }

        common_cases = sorted(set(case_to_images.keys()) & set(case_to_label.keys()))
        if not common_cases:
            raise ValueError("No patient common for imagesTr and labelsTr.")

        missing_labels = sorted(set(case_to_images.keys()) - set(case_to_label.keys()))
        missing_images = sorted(set(case_to_label.keys()) - set(case_to_images.keys()))
        if missing_labels or missing_images:
            raise ValueError(
                "Images/labels not fully. "
                f"without label: {missing_labels[:3]} | without images: {missing_images[:3]}"
            )

        return [
            {"image": case_to_images[case_id], "label": case_to_label[case_id]}
            for case_id in common_cases
        ]

    @staticmethod
    def _train_transforms(patch_size: Sequence[int]) -> Compose:
        return Compose(
            [
                LoadImaged(keys=["image", "label"]),
                EnsureChannelFirstd(keys="image"),
                ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
                Orientationd(keys=["image", "label"], axcodes="RAS"),
                Spacingd(
                    keys=["image", "label"],
                    pixdim=(1.0, 1.0, 1.0),
                    mode=("bilinear", "nearest"),
                ),
                CropForegroundd(keys=["image", "label"], source_key="image"),
                NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
                RandCropByPosNegLabeld(
                    keys=["image", "label"],
                    label_key="label",
                    spatial_size=patch_size,
                    pos=1,
                    neg=1,
                    num_samples=2,
                    image_key="image",
                    image_threshold=0,
                ),
                RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),
                RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),
                RandFlipd(keys=["image", "label"], spatial_axis=2, prob=0.5),
                RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
                RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
                EnsureTyped(keys=["image", "label"]),
            ]
        )

    @staticmethod
    def _val_transforms() -> Compose:
        return Compose(
            [
                LoadImaged(keys=["image", "label"]),
                EnsureChannelFirstd(keys="image"),
                ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
                Orientationd(keys=["image", "label"], axcodes="RAS"),
                Spacingd(
                    keys=["image", "label"],
                    pixdim=(1.0, 1.0, 1.0),
                    mode=("bilinear", "nearest"),
                ),
                CropForegroundd(keys=["image", "label"], source_key="image"),
                NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
                EnsureTyped(keys=["image", "label"]),
            ]
        )

    @classmethod
    def get_dataloaders(
        cls,
        data_root: str = "data",
        batch_size: int = 1,
        num_workers: int = 2,
        val_count: int = 8,
        patch_size: Sequence[int] = (96, 96, 96),
    ) -> tuple[DataLoader, DataLoader]:
        task_dir = cls.task_path(data_root=data_root)
        items = cls._build_items(task_dir)
        if len(items) <= val_count:
            raise ValueError()

        train_items = items[:-val_count]
        val_items = items[-val_count:]

        train_ds = CacheDataset(
            data=train_items,
            transform=cls._train_transforms(patch_size),
            cache_rate=1.0,
            num_workers=num_workers,
        )
        val_ds = CacheDataset(
            data=val_items,
            transform=cls._val_transforms(),
            cache_rate=1.0,
            num_workers=num_workers,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        return train_loader, val_loader