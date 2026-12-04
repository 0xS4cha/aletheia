from __future__ import annotations

from typing import Any

import torch

from aletheia.model.labels import labels_for
from aletheia.model.unet import create_loss, create_unet_3d


def test_unet_forward(tiny_model: dict[str, Any]) -> None:
    model = create_unet_3d(tiny_model)
    out = model(torch.rand(1, 4, 16, 16, 16))
    assert out.shape == (1, 3, 16, 16, 16)
    loss = create_loss()(out, torch.randint(0, 2, out.shape).float())
    assert loss.item() > 0


def test_labels_from_config(config: dict[str, Any]) -> None:
    assert [label.key for label in labels_for(config, 3)] == ["tc", "wt", "et"]
    assert [label.key for label in labels_for(config, 2)] == ["class0", "class1"]
