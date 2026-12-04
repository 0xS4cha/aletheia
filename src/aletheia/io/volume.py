from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

NIFTI_SUFFIX = ".nii.gz"
MODALITY_PATTERN = re.compile(r"^(?P<case>.+)_\d{4}\.nii\.gz$")


def is_nifti(path: Path) -> bool:
    return path.name.endswith(NIFTI_SUFFIX) and not path.name.startswith(".")


def list_nifti(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path] if is_nifti(path) else []
    if path.is_dir():
        return sorted(p for p in path.glob(f"*{NIFTI_SUFFIX}") if is_nifti(p))
    raise FileNotFoundError(f"Path not found: {path}")


def case_id(path: Path) -> str:
    match = MODALITY_PATTERN.match(path.name)
    if match:
        return match.group("case")
    return path.name.removesuffix(NIFTI_SUFFIX)


def group_cases(paths: list[Path]) -> dict[str, list[str]]:
    cases: dict[str, list[str]] = {}
    for path in paths:
        cases.setdefault(case_id(path), []).append(str(path))
    return {case: sorted(files) for case, files in sorted(cases.items())}


def image_entry(files: list[str]) -> str | list[str]:
    return files[0] if len(files) == 1 else files


def find_cases(input_path: Path) -> list[dict[str, Any]]:
    input_path = Path(input_path)
    paths = list_nifti(input_path)
    if not paths:
        raise ValueError(f"No {NIFTI_SUFFIX} file in {input_path}")
    if input_path.is_file():
        target = case_id(input_path)
        siblings = [p for p in list_nifti(input_path.parent) if case_id(p) == target]
        paths = siblings if MODALITY_PATTERN.match(input_path.name) else [input_path]
    return [
        {"case_id": case, "image": image_entry(files), "source": files[0]}
        for case, files in group_cases(paths).items()
    ]


def load_volume(path: Path) -> tuple[np.ndarray, Any]:
    image: Any = nib.load(str(path))
    data = np.asarray(image.get_fdata(), dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0), image


def normalize(volume: np.ndarray) -> np.ndarray:
    vmin, vmax = float(volume.min()), float(volume.max())
    if vmax <= vmin:
        return np.zeros_like(volume, dtype=np.float32)
    return ((volume - vmin) / (vmax - vmin)).astype(np.float32)


def voxel_volume_mm3(image: Any) -> float:
    return float(np.prod(image.header.get_zooms()[:3]))
