from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from ..io.volume import list_nifti, load_volume


def view_slices(path: Path) -> None:
    paths = list_nifti(Path(path))
    if not paths:
        raise ValueError(f"No .nii.gz file in {path}")

    state: dict[str, Any] = {"index": 0, "volume": load_volume(paths[0])[0]}
    fig, ax = plt.subplots(figsize=(8, 7))
    plt.subplots_adjust(bottom=0.22)
    ax.set_axis_off()
    depth = state["volume"].shape[2] - 1
    artist = ax.imshow(state["volume"][:, :, depth // 2], cmap="gray")

    z_slider = Slider(fig.add_axes((0.12, 0.12, 0.76, 0.03)), "Z slice (axial)", 0.0, 1.0, valinit=0.5)
    file_slider = None
    if len(paths) > 1:
        file_slider = Slider(
            fig.add_axes((0.12, 0.06, 0.76, 0.03)), "File", 0, len(paths) - 1, valinit=0, valstep=1
        )

    def refresh(_value: float = 0.0) -> None:
        volume = state["volume"]
        z_max = volume.shape[2] - 1
        z = int(round(z_slider.val * z_max))
        slice_2d = volume[:, :, z]
        artist.set_data(slice_2d)
        vmin, vmax = float(np.min(slice_2d)), float(np.max(slice_2d))
        if vmax > vmin:
            artist.set_clim(vmin, vmax)
        ax.set_title(f"{paths[state['index']].name} — Z={z}/{z_max} — shape={volume.shape}")
        fig.canvas.draw_idle()

    def change_file(value: float) -> None:
        state["index"] = int(value)
        state["volume"] = load_volume(paths[state["index"]])[0]
        refresh()

    z_slider.on_changed(refresh)
    if file_slider is not None:
        file_slider.on_changed(change_file)
    refresh()
    plt.show()
