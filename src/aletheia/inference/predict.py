from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import torch
from monai.data import DataLoader, Dataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.transforms import Activationsd, AsDiscreted, Compose, Invertd
from tqdm import tqdm

from ..io.volume import find_cases
from ..model.labels import labels_for
from ..model.unet import create_unet_3d
from ..preprocess.transforms import predict_transforms
from ..runtime import autocast, resolve_device

logger = logging.getLogger(__name__)


def load_model(
    checkpoint_path: Path, config: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config", config["model"])
    model = create_unet_3d(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, model_config, checkpoint.get("preprocess", config["preprocess"])


def save_prediction(pred: np.ndarray, source: str, case: str, output_dir: Path, suffixes: list[str]) -> None:
    reference: Any = nib.load(source)
    for channel, suffix in zip(pred, suffixes):
        image = nib.Nifti1Image(channel.astype(np.uint8), affine=reference.affine, header=reference.header.copy())
        image.set_data_dtype(np.uint8)
        nib.save(image, str(output_dir / f"{case}_pred_{suffix}.nii.gz"))


def predict(config: dict[str, Any], input_path: Path) -> Path:
    cfg = config["predict"]
    threshold = float(cfg["threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in ]0, 1[, got {threshold}")

    device = resolve_device(config.get("device", "auto"))
    model, model_config, preprocess = load_model(Path(cfg["checkpoint"]), config, device)
    items = find_cases(Path(input_path))
    pre = predict_transforms(preprocess)
    post = Compose(
        [
            Invertd(keys="pred", transform=pre, orig_keys="image", nearest_interp=False, to_tensor=True),
            Activationsd(keys="pred", sigmoid=True),
            AsDiscreted(keys="pred", threshold=threshold),
        ]
    )
    loader = DataLoader(Dataset(items, transform=pre), batch_size=1, shuffle=False, num_workers=int(cfg["num_workers"]))

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    channels = int(model_config["out_channels"])
    suffixes = [label.key for label in labels_for(config, channels)]

    with torch.no_grad():
        for batch in tqdm(loader, desc="Prediction", leave=False):
            with autocast(device):
                logits = cast(torch.Tensor, sliding_window_inference(
                    batch["image"].to(device),
                    roi_size=tuple(cfg["roi_size"]),
                    sw_batch_size=int(cfg["sw_batch_size"]),
                    predictor=model,
                ))
            batch["pred"] = logits.float().cpu()
            for item in decollate_batch(batch):
                item = post(item)
                pred = np.asarray(item["pred"].numpy(), dtype=np.uint8)
                save_prediction(pred, item["source"], item["case_id"], output_dir, suffixes)
                logger.info("saved prediction of %s in %s", item["case_id"], output_dir)
    return output_dir
