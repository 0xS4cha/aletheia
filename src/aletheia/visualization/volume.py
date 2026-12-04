from __future__ import annotations

from pathlib import Path
from typing import Any

import pyvista as pv

from ..io.volume import list_nifti, load_volume, normalize
from .common import surface, to_grid


def view_volume(path: Path, config: dict[str, Any]) -> None:
    paths = list_nifti(Path(path))
    if not paths:
        raise ValueError(f"No .nii.gz file in {path}")

    vis = config["visualization"]
    plotter: Any = pv.Plotter(title="Aletheia")
    plotter.set_background(vis["background"])
    state: dict[str, Any] = {
        "index": 0,
        "opacity": float(vis["opacity_unit"]),
        "iso": float(vis["iso_threshold"]),
        "volume": None,
    }

    def refresh() -> None:
        volume = state["volume"]
        for name in ("volume", "iso", "outline", "title"):
            plotter.remove_actor(name)
        grid = to_grid(volume, "intensity")
        plotter.add_volume(
            grid,
            scalars="intensity",
            cmap=vis["cmap"],
            opacity="sigmoid_6",
            opacity_unit_distance=state["opacity"],
            shade=True,
            diffuse=0.9,
            specular=0.2,
            specular_power=15.0,
            show_scalar_bar=False,
            name="volume",
        )
        border = surface(volume, state["iso"], 50)
        if border is not None:
            plotter.add_mesh(
                border, color="tomato", opacity=0.5, specular=0.4, smooth_shading=True, name="iso"
            )
        plotter.add_mesh(grid.outline(), color="white", line_width=1, name="outline")
        plotter.add_text(
            f"{paths[state['index']].name} — shape={volume.shape} — "
            f"opacity={state['opacity']:.2f} — iso={state['iso']:.2f}",
            position="upper_left",
            font_size=10,
            color="white",
            name="title",
        )

    def load(index: float) -> None:
        state["index"] = int(round(index))
        state["volume"] = normalize(load_volume(paths[state["index"]])[0])
        refresh()

    def setter(key: str) -> Any:
        def update(value: float) -> None:
            state[key] = float(value)
            refresh()

        return update

    load(0)
    plotter.camera_position = "iso"
    plotter.add_axes(interactive=True)
    plotter.add_slider_widget(
        setter("opacity"), [0.01, 0.25], value=state["opacity"], title="Volume opacity",
        style="modern", pointa=(0.1, 0.03), pointb=(0.45, 0.03),
    )
    plotter.add_slider_widget(
        setter("iso"), [0.05, 0.95], value=state["iso"], title="Iso threshold",
        style="modern", pointa=(0.55, 0.03), pointb=(0.9, 0.03),
    )
    if len(paths) > 1:
        plotter.add_slider_widget(
            load, [0, len(paths) - 1], value=0, title="File", fmt="%.0f",
            style="modern", pointa=(0.1, 0.10), pointb=(0.9, 0.10),
        )
    plotter.show()
