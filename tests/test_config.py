from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from aletheia.config import load_config, with_overrides


def test_default_config_sections(config: dict[str, Any]) -> None:
    for section in ("dataset", "model", "preprocess", "train", "predict", "labels", "visualization"):
        assert section in config
    assert config["model"]["out_channels"] == len(config["labels"])


def test_overrides_skip_none(config: dict[str, Any]) -> None:
    merged = with_overrides(config, "train", epochs=3, seed=None)
    assert merged["train"]["epochs"] == 3
    assert merged["train"]["seed"] == config["train"]["seed"]
    assert config["train"]["epochs"] != 3 or merged is not config


def test_missing_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
