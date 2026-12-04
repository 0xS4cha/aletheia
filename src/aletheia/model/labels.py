from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FALLBACK_COLORS = ("green", "red", "blue", "orange", "purple", "cyan")


@dataclass(frozen=True, slots=True)
class Label:
    key: str
    name: str
    color: str


def labels_for(config: dict[str, Any], channels: int) -> list[Label]:
    specs = config.get("labels", {})
    if len(specs) == channels:
        return [Label(key, spec["name"], spec["color"]) for key, spec in specs.items()]
    return [
        Label(f"class{i}", f"Class {i}", FALLBACK_COLORS[i % len(FALLBACK_COLORS)])
        for i in range(channels)
    ]
