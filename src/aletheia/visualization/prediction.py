from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pyvista as pv

from ..io.volume import case_id, load_volume, normalize, voxel_volume_mm3
from ..model.labels import Label, labels_for
from .common import surface, to_grid


def _masks(pred_dir: Path, case: str, config: dict[str, Any]) -> list[tuple[Label, np.ndarray]]:
    channels = len(list(pred_dir.glob(f"{case}_pred_*.nii.gz")))
    found = []
    for label in labels_for(config, channels):
        path = pred_dir / f"{case}_pred_{label.key}.nii.gz"
        if path.is_file():
            image: Any = nib.load(str(path))
            found.append((label, np.asarray(image.get_fdata(), dtype=np.uint8)))
    return found


def view_prediction(image_path: Path, pred_dir: Path, label_dir: Path | None, config: dict[str, Any]) -> None:
    image_path, pred_dir = Path(image_path), Path(pred_dir)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    case = case_id(image_path)
    masks = _masks(pred_dir, case, config)
    if not masks:
        raise FileNotFoundError(f"No prediction for {case} in {pred_dir}, run `aletheia predict` first.")

    vis = config["visualization"]
    raw, image = load_volume(image_path)
    grid = to_grid(normalize(raw), "intensity")
    voxel_mm3 = voxel_volume_mm3(image)

    plotter: Any = pv.Plotter(title=f"Aletheia - Prediction: {case}")
    plotter.set_background(vis["background"])
    base = plotter.add_volume(
        grid, scalars="intensity", cmap=vis["cmap"], opacity="sigmoid_6",
        opacity_unit_distance=float(vis["opacity_unit"]), show_scalar_bar=False, name="base",
    )
    base.SetVisibility(False)
    slices = plotter.add_mesh(
        grid.slice_orthogonal(), scalars="intensity", cmap=vis["cmap"], show_scalar_bar=False, name="slices"
    )

    toggles: list[tuple[str, Any, str, bool]] = [
        ("Base Volume", base, "white", False),
        ("Ortho Slices", slices, "white", True),
    ]
    info = [f"Case: {case}", "", "Volumes:"]

    if label_dir is not None:
        truth_path = Path(label_dir) / f"{case}.nii.gz"
        if truth_path.is_file():
            truth_image: Any = nib.load(str(truth_path))
            truth = (np.asarray(truth_image.get_fdata()) > 0).astype(np.uint8)
            info.append(f"GT: {truth.sum() * voxel_mm3 / 1000:.2f} mL")
            mesh = surface(truth, 0.5, 100)
            if mesh is not None:
                actor = plotter.add_mesh(
                    mesh, color=vis["ground_truth_color"], opacity=0.35, specular=0.3,
                    smooth_shading=True, name="truth",
                )
                toggles.append(("Ground Truth", actor, vis["ground_truth_color"], True))

    for label, mask in masks:
        info.append(f"{label.key.upper()} ({label.name}): {mask.sum() * voxel_mm3 / 1000:.2f} mL")
        mesh = surface(mask, 0.5, 100)
        if mesh is not None:
            actor = plotter.add_mesh(
                mesh, color=label.color, opacity=0.6, specular=0.4, smooth_shading=True, name=label.key
            )
            toggles.append((f"Mask {label.key.upper()}", actor, label.color, True))

    plotter.add_text("\n".join(info), position="upper_left", font_size=10, color="white")
    for row, (text, actor, color, visible) in enumerate(toggles):
        y = 20 + 30 * row
        actor.SetVisibility(visible)
        plotter.add_checkbox_button_widget(
            actor.SetVisibility, value=visible, position=(10, y), size=20, color_on=color, color_off="gray"
        )
        plotter.add_text(text, position=(40, y), font_size=8, color="white")
    plotter.camera_position = "iso"
    plotter.add_axes(interactive=True)
    plotter.show()
