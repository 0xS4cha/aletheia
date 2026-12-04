from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_PKG_DIR = Path(__file__).resolve().parent


def repo_root() -> Path:
    if _PKG_DIR.parent.name == "src":
        return _PKG_DIR.parent.parent
    return Path.cwd()


def default_config_path() -> Path:
    return repo_root() / "config" / "default.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    if path is not None and not Path(path).is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    candidates = [Path(path)] if path is not None else []
    candidates += [Path.cwd() / "config" / "default.yaml", default_config_path()]
    for candidate in candidates:
        if candidate.is_file():
            with candidate.open(encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            if not isinstance(data, dict):
                raise ValueError(f"Invalid configuration in {candidate}")
            return data
    raise FileNotFoundError("No config/default.yaml file found.")


def with_overrides(config: dict[str, Any], section: str, **values: Any) -> dict[str, Any]:
    merged = copy.deepcopy(config)
    target = merged.setdefault(section, {})
    for key, value in values.items():
        if value is not None:
            target[key] = value
    return merged
