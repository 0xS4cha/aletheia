from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest

from aletheia.config import load_config


@pytest.fixture
def config() -> dict[str, Any]:
    return load_config()


@pytest.fixture
def tiny_model() -> dict[str, Any]:
    return {"in_channels": 4, "out_channels": 3, "channels": [4, 8], "strides": [2], "num_res_units": 0}


def write_nifti(path: Path, data: np.ndarray, zooms: tuple[float, ...] = (1.0, 1.0, 1.0)) -> Path:
    affine = np.diag([*zooms, 1.0])
    nib.save(nib.Nifti1Image(data, affine), str(path))
    return path


@pytest.fixture
def brats_case(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    images, labels = tmp_path / "imagesTr", tmp_path / "labelsTr"
    images.mkdir()
    labels.mkdir()
    write_nifti(images / "BRATS_001.nii.gz", rng.random((20, 18, 14, 4), dtype=np.float32), (1.5, 1.5, 2.0))
    label = np.zeros((20, 18, 14), dtype=np.uint8)
    label[6:12, 6:12, 4:9] = 2
    write_nifti(labels / "BRATS_001.nii.gz", label, (1.5, 1.5, 2.0))
    return images / "BRATS_001.nii.gz"
