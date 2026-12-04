from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aletheia.io.dataset import build_items, split_items
from aletheia.io.volume import case_id, find_cases, group_cases, list_nifti, normalize


def _touch(directory: Path, *names: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).touch()


def test_case_id() -> None:
    assert case_id(Path("BRATS_001_0002.nii.gz")) == "BRATS_001"
    assert case_id(Path("BRATS_001.nii.gz")) == "BRATS_001"


def test_list_nifti_skips_hidden(tmp_path: Path) -> None:
    _touch(tmp_path, "a.nii.gz", "._a.nii.gz", "b.txt")
    assert [p.name for p in list_nifti(tmp_path)] == ["a.nii.gz"]


def test_group_cases_by_modality(tmp_path: Path) -> None:
    _touch(tmp_path, "X_0001.nii.gz", "X_0000.nii.gz", "Y_0000.nii.gz")
    groups = group_cases(list_nifti(tmp_path))
    assert list(groups) == ["X", "Y"]
    assert [Path(p).name for p in groups["X"]] == ["X_0000.nii.gz", "X_0001.nii.gz"]


def test_find_cases_from_modality_file(tmp_path: Path) -> None:
    _touch(tmp_path, "X_0000.nii.gz", "X_0001.nii.gz", "Y_0000.nii.gz")
    cases = find_cases(tmp_path / "X_0001.nii.gz")
    assert len(cases) == 1
    assert cases[0]["case_id"] == "X"
    assert len(cases[0]["image"]) == 2


def test_find_cases_single_file(tmp_path: Path) -> None:
    _touch(tmp_path, "BRATS_001.nii.gz", "BRATS_002.nii.gz")
    cases = find_cases(tmp_path / "BRATS_001.nii.gz")
    path = str(tmp_path / "BRATS_001.nii.gz")
    assert cases == [{"case_id": "BRATS_001", "image": path, "source": path}]


def test_build_items_detects_mismatch(tmp_path: Path) -> None:
    _touch(tmp_path / "imagesTr", "A.nii.gz", "B.nii.gz")
    _touch(tmp_path / "labelsTr", "A.nii.gz")
    with pytest.raises(ValueError):
        build_items(tmp_path)


def test_build_items_missing_dataset(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_items(tmp_path)


def test_split_is_seeded_and_disjoint() -> None:
    items = [{"case_id": str(i)} for i in range(10)]
    train, val = split_items(items, 3, seed=1)
    assert len(train) == 7 and len(val) == 3
    assert {i["case_id"] for i in train}.isdisjoint(i["case_id"] for i in val)
    assert split_items(items, 3, seed=1) == (train, val)
    with pytest.raises(ValueError):
        split_items(items, 10, seed=1)


def test_normalize() -> None:
    assert normalize(np.full((2, 2, 2), 5.0)).max() == 0.0
    out = normalize(np.array([[[1.0, 3.0]]]))
    assert out.min() == 0.0 and out.max() == 1.0
