from pathlib import Path
from typing import Any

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
			return f"{paths[file_i].name} — Z={z}/{z_max} — shape={tuple(vol.shape)}"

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
			nonlocal vol, z_max, file_idx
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
			return np.asarray(nib.load(str(paths[i])).get_fdata())

		vol = load_vol(0)
		z_max = vol.shape[2] - 1
		z0 = z_max // 2

		plotter = pv.Plotter(title="Lumina-Scan")
		plotter.set_background("black")
		mesh_actor: list[Any] = [None]
		label_actor: list[Any] = [None]

		def title_for(file_i: int, z: int, zm: int, v: np.ndarray) -> str:
			return f"{paths[file_i].name} — Z={z}/{zm} — shape={tuple(v.shape)}"

		state = {"vol": vol, "z_max": z_max, "file_idx": 0, "z_norm": (z0 / z_max) if z_max > 0 else 0.0}

		def refresh_display() -> None:
			v = state["vol"]
			zm = state["z_max"]
			fi = state["file_idx"]
			zn = state["z_norm"]
			z = int(round(zn * zm)) if zm > 0 else 0
			mesh = self._axial_slice_mesh(v, z)
			slice_2d = self._axial_slice(v, z)
			vmin, vmax = float(np.min(slice_2d)), float(np.max(slice_2d))
			clim = None if vmax <= vmin else (vmin, vmax)
			if mesh_actor[0] is not None:
				plotter.remove_actor(mesh_actor[0])
			if label_actor[0] is not None:
				plotter.remove_actor(label_actor[0])
			mesh_actor[0] = plotter.add_mesh(
				mesh,
				cmap="gray",
				clim=clim,
				show_scalar_bar=False,
				lighting=False,
			)
			label_actor[0] = plotter.add_text(
				title_for(fi, z, zm, v),
				position="upper_left",
				font_size=10,
				color="white",
				viewport=True,
			)

		def on_z_change(value: float) -> None:
			state["z_norm"] = float(value)
			refresh_display()

		def on_file_change(value: float) -> None:
			state["file_idx"] = int(round(value))
			state["vol"] = load_vol(state["file_idx"])
			state["z_max"] = state["vol"].shape[2] - 1
			zm = state["z_max"]
			z = int(round(state["z_norm"] * zm)) if zm > 0 else 0
			state["z_norm"] = (z / zm) if zm > 0 else 0.0
			refresh_display()

		refresh_display()

		plotter.add_slider_widget(
			on_z_change,
			[0.0, 1.0],
			value=state["z_norm"],
			title="Z slice (axial)",
			style="modern",
			pointa=(0.1, 0.02),
			pointb=(0.9, 0.02),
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
