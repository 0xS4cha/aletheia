from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch

from aletheia.config import with_overrides
from aletheia.inference.predict import predict
from aletheia.model.unet import create_unet_3d
from aletheia.preprocess.transforms import val_transforms
from aletheia.io.dataset import build_items


def test_val_transforms_match_labels(config: dict[str, Any], brats_case: Path) -> None:
    item = val_transforms(config["preprocess"])(build_items(brats_case.parent.parent)[0])
    assert item["image"].shape[0] == 4
    assert item["label"].shape[0] == 3
    assert item["image"].shape[1:] == item["label"].shape[1:]


def test_predict_writes_masks_in_source_space(
    config: dict[str, Any], tiny_model: dict[str, Any], brats_case: Path, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state_dict": create_unet_3d(tiny_model).state_dict(), "model_config": tiny_model}, checkpoint)
    config = with_overrides(
        config,
        "predict",
        checkpoint=str(checkpoint),
        output_dir=str(tmp_path / "preds"),
        roi_size=[16, 16, 16],
    )
    config["device"] = "cpu"
    output_dir = predict(config, brats_case)

    source = nib.load(str(brats_case))
    for suffix in ("tc", "wt", "et"):
        mask = nib.load(str(output_dir / f"BRATS_001_pred_{suffix}.nii.gz"))
        assert mask.shape == source.shape[:3]
        assert np.allclose(mask.affine, source.affine)
        assert set(np.unique(np.asarray(mask.dataobj))) <= {0, 1}
