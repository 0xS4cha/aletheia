from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any

from ..config import load_config
from ..log import setup_logging
from .volume import group_cases, image_entry, list_nifti

logger = logging.getLogger(__name__)


def task_dir(config: dict[str, Any]) -> Path:
    dataset = config["dataset"]
    return Path(dataset["root"]) / dataset["folder"]


def download(config: dict[str, Any]) -> Path:
    from monai.apps import download_and_extract

    dataset = config["dataset"]
    root = Path(dataset["root"])
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{dataset['folder']}.tar"
    download_and_extract(dataset["url"], str(archive), str(root))
    return task_dir(config)


def build_items(directory: Path) -> list[dict[str, Any]]:
    images_dir, labels_dir = directory / "imagesTr", directory / "labelsTr"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Dataset not found in {directory}, run `aletheia download` first.")
    images = group_cases(list_nifti(images_dir))
    labels = {case: files[0] for case, files in group_cases(list_nifti(labels_dir)).items()}
    missing_labels = sorted(images.keys() - labels.keys())
    missing_images = sorted(labels.keys() - images.keys())
    if missing_labels or missing_images:
        raise ValueError(
            f"Images and labels do not match: without label {missing_labels[:3]}, "
            f"without image {missing_images[:3]}"
        )
    if not images:
        raise ValueError(f"No case found in {directory}")
    return [
        {"case_id": case, "image": image_entry(files), "label": labels[case]}
        for case, files in images.items()
    ]


def split_items(
    items: list[dict[str, Any]], val_count: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < val_count < len(items):
        raise ValueError(f"val_count must be between 1 and {len(items) - 1}, got {val_count}")
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    return shuffled[val_count:], shuffled[:val_count]


def main() -> int:
    parser = argparse.ArgumentParser(prog="aletheia-dataset", description="Download the MSD Brain Tumour dataset")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--root", type=str, default=None)
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.root:
        config["dataset"]["root"] = args.root
    try:
        logger.info("dataset ready in %s", download(config))
    except (OSError, ValueError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
