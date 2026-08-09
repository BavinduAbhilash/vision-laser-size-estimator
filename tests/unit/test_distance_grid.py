from __future__ import annotations

import numpy as np
import pytest

from size_estimator.geometry.grid import build_distance_grid
from size_estimator.geometry.quadtree import weighted_cell_pixel_area


def test_grid_covers_object_with_fixed_size_cells() -> None:
    mask = np.zeros((40, 50), dtype=np.uint8)
    mask[10:30, 20:40] = 255

    cells = build_distance_grid(
        mask,
        10,
        10,
        outside_threshold=0.0,
        inside_threshold=1.0,
    )

    assert len(cells) == 4
    assert all((cell.width, cell.height) == (10, 10) for cell in cells)
    assert all(not cell.is_partial for cell in cells)


def test_partial_grid_cells_preserve_weighted_mask_area() -> None:
    mask = np.zeros((37, 43), dtype=np.uint8)
    mask[7:31, 8:36] = 255
    mask[12:18, 8:15] = 0

    cells = build_distance_grid(
        mask,
        9,
        7,
        outside_threshold=0.0,
        inside_threshold=1.0,
    )

    assert any(cell.is_partial for cell in cells)
    assert weighted_cell_pixel_area(cells) == pytest.approx(float(np.count_nonzero(mask)))


def test_empty_mask_has_no_grid_cells() -> None:
    assert (
        build_distance_grid(
            np.zeros((20, 20), dtype=np.uint8),
            5,
            5,
            outside_threshold=0.0,
            inside_threshold=1.0,
        )
        == ()
    )
