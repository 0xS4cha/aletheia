from __future__ import annotations

import numpy as np
import pyvista as pv


def to_grid(volume: np.ndarray, name: str) -> pv.ImageData:
    grid = pv.ImageData(dimensions=volume.shape)
    grid.point_data[name] = np.asarray(volume).ravel(order="F")
    return grid


def surface(volume: np.ndarray, level: float, iterations: int) -> pv.PolyData | None:
    if not np.any(volume > level):
        return None
    contour = to_grid(volume, "values").contour([level], scalars="values")
    if contour.n_cells == 0:
        return None
    return contour.smooth(n_iter=iterations, relaxation_factor=0.1)
