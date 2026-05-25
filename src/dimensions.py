from pathlib import Path
import re

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pyvista as pv
from matplotlib.widgets import Slider


class Dimensions:
    def __init__(self):
        pass

    @staticmethod
    def _axial_slice(vol: np.ndarray, z: int) -> np.ndarray:
        z = int(np.clip(z, 0, vol.shape[2] - 1))
        if vol.ndim == 4:
            return np.asarray(vol[:, :, z, 0])
        return np.asarray(vol[:, :, z])

    def _axial_slice_mesh(self, vol: np.ndarray, z: int) -> pv.ImageData:
        sl = self._axial_slice(vol, z)
        ni, nj = sl.shape
        grid = pv.ImageData(dimensions=(ni, nj, 1))
        grid.point_data["slice"] = np.asarray(sl).ravel(order="F")
        return grid

    def view(self, dir_path: str) -> None:
        paths = sorted(
            p
            for p in Path(dir_path).glob("*.nii.gz")
            if not p.name.startswith(".")
        )
        if not paths:
            raise ValueError(f"No .nii.gz files in: {dir_path}")

        def load_vol(i: int) -> np.ndarray:
            return np.asarray(nib.load(str(paths[i])).get_fdata())

        vol = load_vol(0)
        z_max = vol.shape[2] - 1
        z0 = z_max // 2

        fig, ax = plt.subplots(figsize=(8, 7))
        plt.subplots_adjust(bottom=0.22)

        im_artist = ax.imshow(self._axial_slice(vol, z0), cmap="gray")
        ax.set_axis_off()

        def title_for(file_i: int, z: int) -> str:
            return (
                f"{paths[file_i].name} — Z={z}/{z_max} — "
                f"shape={tuple(vol.shape)}"
            )

        ax.set_title(title_for(0, z0))

        ax_z = fig.add_axes((0.12, 0.12, 0.76, 0.03))
        z_norm = z0 / z_max if z_max > 0 else 0.0
        slider_z = Slider(ax_z, "Z slice (axial)", 0.0, 1.0, valinit=z_norm)

        slider_file = None
        if len(paths) > 1:
            ax_f = fig.add_axes((0.12, 0.06, 0.76, 0.03))
            slider_file = Slider(
                ax_f,
                "File",
                0,
                len(paths) - 1,
                valinit=0,
                valstep=1,
            )

        file_idx = 0

        def refresh_display() -> None:
            zn = slider_z.val
            z = int(round(zn * z_max)) if z_max > 0 else 0
            slice_2d = self._axial_slice(vol, z)
            im_artist.set_data(slice_2d)
            vmin, vmax = float(np.min(slice_2d)), float(np.max(slice_2d))
            if vmax > vmin:
                im_artist.set_clim(vmin, vmax)
            ax.set_title(title_for(file_idx, z))
            fig.canvas.draw_idle()

        def on_z_change(_val: float) -> None:
            refresh_display()

        def on_file_change(_val: float) -> None:
            nonlocal vol, z_max, file_idx
            if slider_file is None:
                return
            file_idx = int(slider_file.val)
            vol = load_vol(file_idx)
            z_max = vol.shape[2] - 1
            zn = slider_z.val
            z = int(round(zn * z_max)) if z_max > 0 else 0
            zn_new = (z / z_max) if z_max > 0 else 0.0
            slider_z.eventson = False
            slider_z.set_val(zn_new)
            slider_z.eventson = True
            refresh_display()

        slider_z.on_changed(on_z_change)
        if slider_file is not None:
            slider_file.on_changed(on_file_change)

        plt.show()

    def view_pyvista(self, dir_path: str) -> None:
        paths = sorted(
            p
            for p in Path(dir_path).glob("*.nii.gz")
            if not p.name.startswith(".")
        )
        if not paths:
            raise ValueError(f"No .nii.gz files in: {dir_path}")

        def load_vol(i: int) -> np.ndarray:
            arr = np.asarray(nib.load(str(paths[i])).get_fdata())
            if arr.ndim == 4:
                return arr[:, :, :, 0]
            return arr

        def normalize(vol: np.ndarray) -> np.ndarray:
            vol = np.nan_to_num(
                vol.astype(np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            vmin = float(np.min(vol))
            vmax = float(np.max(vol))
            if vmax <= vmin:
                return np.zeros_like(vol, dtype=np.float32)
            return (vol - vmin) / (vmax - vmin)

        def build_grid(norm_vol: np.ndarray) -> pv.ImageData:
            ni, nj, nk = norm_vol.shape
            grid = pv.ImageData(dimensions=(ni, nj, nk))
            grid.point_data["intensity"] = np.asarray(norm_vol).ravel(
                order="F"
            )
            return grid

        plotter = pv.Plotter(title="Aletheia")
        plotter.set_background("black")
        volume_actor = [None]
        slices_actor = [None]
        iso_actor = [None]
        label_actor = [None]
        outline_actor = [None]

        state = {
            "file_idx": 0,
            "opacity_unit": 0.08,
            "iso_threshold": 0.55,
            "grid": None,
            "norm_vol": None,
        }

        def title_for(file_i: int, shape: tuple[int, int, int]) -> str:
            return (
                f"{paths[file_i].name} — shape={shape} — "
                f"opacity={state['opacity_unit']:.2f} — "
                f"iso={state['iso_threshold']:.2f}"
            )

        def clear_actor(holder: list[object | None]) -> None:
            if holder[0] is not None:
                plotter.remove_actor(holder[0])
                holder[0] = None

        def refresh_display() -> None:
            norm_vol = state["norm_vol"]
            grid = state["grid"]
            if norm_vol is None or grid is None:
                return

            clear_actor(volume_actor)
            clear_actor(slices_actor)
            clear_actor(iso_actor)
            clear_actor(label_actor)
            clear_actor(outline_actor)

            volume_actor[0] = plotter.add_volume(
                grid,
                scalars="intensity",
                cmap="bone",
                opacity="sigmoid_6",
                opacity_unit_distance=state["opacity_unit"],
                shade=True,
                diffuse=0.9,
                specular=0.2,
                specular_power=15.0,
                blending="composite",
                show_scalar_bar=False,
            )

            try:
                border = grid.contour(
                    [state["iso_threshold"]],
                    scalars="intensity",
                )
                if border.n_cells > 0:
                    border = border.smooth(
                        n_iter=50,
                        relaxation_factor=0.1,
                    )
                    iso_actor[0] = plotter.add_mesh(
                        border,
                        color="tomato",
                        opacity=0.5,
                        ambient=0.1,
                        diffuse=0.8,
                        specular=0.4,
                        smooth_shading=True,
                    )
            except Exception:
                iso_actor[0] = None

            outline_actor[0] = plotter.add_mesh(
                grid.outline(),
                color="white",
                line_width=1,
            )
            label_actor[0] = plotter.add_text(
                title_for(state["file_idx"], tuple(norm_vol.shape)),
                position="upper_left",
                font_size=10,
                color="white",
                viewport=True,
            )

        def load_and_refresh(file_idx: int) -> None:
            state["file_idx"] = file_idx
            vol = load_vol(file_idx)
            norm_vol = normalize(vol)
            state["norm_vol"] = norm_vol
            state["grid"] = build_grid(norm_vol)
            refresh_display()

        def on_file_change(value: float) -> None:
            load_and_refresh(int(round(value)))

        def on_opacity_change(value: float) -> None:
            state["opacity_unit"] = float(value)
            refresh_display()

        def on_iso_change(value: float) -> None:
            state["iso_threshold"] = float(value)
            refresh_display()

        load_and_refresh(0)
        plotter.camera_position = "iso"
        plotter.add_axes(interactive=True)

        plotter.add_slider_widget(
            on_opacity_change,
            [0.01, 0.25],
            value=state["opacity_unit"],
            title="Volume opacity",
            style="modern",
            pointa=(0.1, 0.03),
            pointb=(0.45, 0.03),
        )
        plotter.add_slider_widget(
            on_iso_change,
            [0.05, 0.95],
            value=state["iso_threshold"],
            title="Iso threshold",
            style="modern",
            pointa=(0.55, 0.03),
            pointb=(0.9, 0.03),
        )
        if len(paths) > 1:
            plotter.add_slider_widget(
                on_file_change,
                [0, len(paths) - 1],
                value=0,
                title="File",
                fmt="%.0f",
                style="modern",
                pointa=(0.1, 0.10),
                pointb=(0.9, 0.10),
            )

        plotter.show()

    def view_prediction_pyvista(
        self,
        image_path: str,
        pred_dir: str,
        label_dir: str = "",
    ) -> None:
        image_path = Path(image_path)
        pred_dir = Path(pred_dir)
        label_dir_path = Path(label_dir) if label_dir else None

        if not image_path.exists():
            raise ValueError(f"Image not found : {image_path}")

        match = re.match(r"^(?P<case>.+)_\d{4}\.nii\.gz$", image_path.name)
        if match:
            case_id = match.group("case")
        else:
            case_id = image_path.name.replace(".nii.gz", "")

        img_nii = nib.load(str(image_path))
        arr = np.asarray(img_nii.get_fdata())
        if arr.ndim == 4:
            arr = arr[:, :, :, 0]

        vol = np.nan_to_num(
            arr.astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        vmin, vmax = float(np.min(vol)), float(np.max(vol))
        if vmax > vmin:
            vol = (vol - vmin) / (vmax - vmin)

        ni, nj, nk = vol.shape
        grid = pv.ImageData(dimensions=(ni, nj, nk))
        grid.point_data["intensity"] = np.asarray(vol).ravel(order="F")

        plotter = pv.Plotter(title=f"Aletheia - Predict : {case_id}")
        plotter.set_background("black")

        base_actor = plotter.add_volume(
            grid,
            scalars="intensity",
            cmap="bone",
            opacity="sigmoid_6",
            opacity_unit_distance=0.08,
            show_scalar_bar=False,
            name="Base Volume",
        )
        base_actor.SetVisibility(False)

        slices_actor = plotter.add_mesh(
            grid.slice_orthogonal(),
            scalars="intensity",
            cmap="bone",
            show_scalar_bar=False,
            name="Ortho Slices",
        )

        pred_colors = {
            "wt": "green",
            "tc": "red",
            "et": "blue",
            "class0": "green",
            "class1": "red",
            "class2": "blue",
        }
        pred_actors = {}
        volumes_info = []

        gt_actor = None
        gt_volume_info = []

        voxel_vol_mm3 = float(np.prod(img_nii.header.get_zooms()[:3]))

        for suffix, color in pred_colors.items():
            pred_file = pred_dir / f"{case_id}_pred_{suffix}.nii.gz"
            if not pred_file.exists():
                continue

            pred_nii = nib.load(str(pred_file))
            pred_arr = np.asarray(pred_nii.get_fdata(), dtype=np.uint8)

            vol_mm3 = np.sum(pred_arr) * voxel_vol_mm3
            volumes_info.append(f"{suffix.upper()}: {vol_mm3 / 1000:.2f} mL")

            if np.any(pred_arr):
                pred_grid = pv.ImageData(dimensions=(ni, nj, nk))
                pred_grid.point_data["mask"] = pred_arr.ravel(order="F")
                contours = pred_grid.contour([0.5], scalars="mask")

                if contours.n_cells > 0:
                    contours = contours.smooth(
                        n_iter=100,
                        relaxation_factor=0.1,
                    )
                    pred_actors[suffix] = plotter.add_mesh(
                        contours,
                        color=color,
                        opacity=0.6,
                        ambient=0.1,
                        diffuse=0.8,
                        specular=0.4,
                        smooth_shading=True,
                        name=f"Mask {suffix.upper()}",
                    )

        if label_dir_path is not None:
            gt_file = label_dir_path / f"{case_id}.nii.gz"
            if gt_file.exists():
                gt_nii = nib.load(str(gt_file))
                gt_arr = np.asarray(gt_nii.get_fdata(), dtype=np.uint8)
                gt_mm3 = np.sum(gt_arr > 0) * voxel_vol_mm3
                gt_volume_info.append(f"GT: {gt_mm3 / 1000:.2f} mL")

                if np.any(gt_arr):
                    gt_grid = pv.ImageData(dimensions=(ni, nj, nk))
                    gt_grid.point_data["mask"] = gt_arr.ravel(order="F")
                    gt_contours = gt_grid.contour([0.5], scalars="mask")
                    if gt_contours.n_cells > 0:
                        gt_contours = gt_contours.smooth(
                            n_iter=100,
                            relaxation_factor=0.1,
                        )
                        gt_actor = plotter.add_mesh(
                            gt_contours,
                            color="yellow",
                            opacity=0.35,
                            ambient=0.1,
                            diffuse=0.8,
                            specular=0.3,
                            smooth_shading=True,
                            name="Ground Truth",
                        )

        info_lines = [f"Case: {case_id}", "", "Volumes:"]
        info_lines.extend(gt_volume_info)
        info_lines.extend(volumes_info)
        info_text = "\n".join(info_lines)
        plotter.add_text(
            info_text,
            position="upper_left",
            font_size=10,
            color="white",
            viewport=True,
        )

        def make_toggle(actor):
            return lambda flag: actor.SetVisibility(flag)

        y_pos = 20

        ui_items = [
            ("Base Volume", base_actor, "white"),
            ("Ortho Slices", slices_actor, "white")
        ] + [
            (f"Mask {s.upper()}", a, pred_colors.get(s))
            for s, a in pred_actors.items()
        ]
        if gt_actor is not None:
            ui_items.append(("Ground Truth", gt_actor, "yellow"))

        for label, actor, col in ui_items:
            is_active = label != "Base Volume"
            plotter.add_checkbox_button_widget(
                make_toggle(actor),
                value=is_active,
                position=(10, y_pos),
                size=20,
                color_on=col,
                color_off="gray",
            )
            plotter.add_text(
                label,
                position=(40, y_pos),
                font_size=8,
                color="white",
            )
            y_pos += 30

        plotter.camera_position = "iso"
        plotter.add_axes(interactive=True)
        plotter.show()
