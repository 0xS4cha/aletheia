from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import nibabel as nib
import numpy as np
import torch
from monai.data import DataLoader, Dataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
)
from tqdm import tqdm

from .model import UNetConfig, create_unet_3d


@dataclass(slots=True)
class PredictConfig:
    checkpoint: str
    input_path: str
    output_dir: str = "outputs/preds"
    threshold: float = 0.5
    roi_x: int = 96
    roi_y: int = 96
    roi_z: int = 96
    sw_batch_size: int = 1
    num_workers: int = 0


def _group_brats_cases(input_path: Path) -> list[dict[str, object]]:
    if input_path.is_file():
        name = input_path.name
        match = re.match(r"^(?P<case>.+)_\d{4}\.nii\.gz$", name)
        if match is None:
            raise ValueError(
                "For BRATS, give a folder of imagesTr or a modalite file"
                " *_0000.nii.gz type"
            )
        case_id = match.group("case")
        candidates = sorted(
            p
            for p in input_path.parent.glob(f"{case_id}_*.nii.gz")
            if not p.name.startswith("._")
        )
        if not candidates:
            raise ValueError(f"No image found for {case_id}.")
        return [{"case_id": case_id, "image": [str(p) for p in candidates]}]

    if not input_path.is_dir():
        raise ValueError(f"Path unknow: {input_path}")

    image_paths = sorted(
        p for p in input_path.glob("*.nii.gz") if not p.name.startswith("._")
    )
    if not image_paths:
        raise ValueError(f"No .nii.gz in {input_path}")

    pattern = re.compile(r"^(?P<case>.+)_\d{4}\.nii\.gz$")
    case_to_images: dict[str, list[str]] = {}
    for img in image_paths:
        match = pattern.match(img.name)
        if match is None:
            continue
        case_id = match.group("case")
        case_to_images.setdefault(case_id, []).append(str(img))

    if not case_to_images:
        return [
            {"case_id": p.name.replace(".nii.gz", ""), "image": [str(p)]}
            for p in image_paths
        ]

    items: list[dict[str, object]] = []
    for case_id in sorted(case_to_images):
        images = sorted(case_to_images[case_id])
        items.append({"case_id": case_id, "image": images})
    return items


def predict(config: PredictConfig) -> Path:
    if not (0.0 < config.threshold < 1.0):
        raise ValueError("threshold must be between 0 and 1.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(config.checkpoint)
    if not checkpoint_path.exists():
        raise ValueError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config_data = checkpoint.get("model_config")
    if model_config_data is not None:
        model_config = UNetConfig(**model_config_data)
    else:
        state_dict = checkpoint["model_state_dict"]
        in_channels = int(
            state_dict["model.0.conv.unit0.conv.weight"].shape[1]
        )
        model_config = UNetConfig(in_channels=in_channels)

    items = _group_brats_cases(Path(config.input_path))
    model = create_unet_3d(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predict_transforms = Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            NormalizeIntensityd(
                keys=["image"],
                nonzero=True,
                channel_wise=True,
            ),
            EnsureTyped(keys=["image"]),
        ]
    )
    dataset = Dataset(data=items, transform=predict_transforms)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    roi_size = (config.roi_x, config.roi_y, config.roi_z)
    class_suffixes = ("tc", "wt", "et")

    with torch.no_grad():
        for batch in tqdm(loader, desc="Predictions", leave=False):
            case_id = str(batch["case_id"][0])
            image = batch["image"].to(device)
            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                pred_logits = sliding_window_inference(
                    image,
                    roi_size=roi_size,
                    sw_batch_size=config.sw_batch_size,
                    predictor=model,
                )
            preds = [torch.sigmoid(p) for p in decollate_batch(pred_logits)]
            pred = (preds[0] > config.threshold).to(torch.uint8).cpu().numpy()

            source_file = items[0]["image"][0]
            for item in items:
                if item["case_id"] == case_id:
                    source_file = item["image"][0]
                    break
            ref_nii = nib.load(str(source_file))
            affine = ref_nii.affine
            header = ref_nii.header.copy()

            pred_channels = int(pred.shape[0])
            suffixes = class_suffixes if pred_channels == 3 else tuple(
                f"class{i}" for i in range(pred_channels)
            )
            for i, suffix in enumerate(suffixes):
                out_name = output_dir / f"{case_id}_pred_{suffix}.nii.gz"
                vol = np.asarray(pred[i], dtype=np.uint8)
                out_nii = nib.Nifti1Image(vol, affine=affine, header=header)
                nib.save(out_nii, str(out_name))
            print(f"Predict save of {case_id} in {output_dir}")

    return output_dir
