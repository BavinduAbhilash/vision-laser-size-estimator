from __future__ import annotations

import cv2
import numpy as np
import pytest

from size_estimator.geometry.quadtree import (
    QuadtreeOptions,
    build_quadtree,
    weighted_cell_pixel_area,
)


def options(maximum_depth: int = 8, minimum_size: int = 2) -> QuadtreeOptions:
    return QuadtreeOptions(
        minimum_cell_width=minimum_size,
        minimum_cell_height=minimum_size,
        maximum_depth=maximum_depth,
        outside_threshold=0.0,
        inside_threshold=1.0,
    )


def test_fully_inside_cell_is_accepted_without_subdivision() -> None:
    mask = np.full((16, 24), 255, dtype=np.uint8)
    cells = build_quadtree(mask, options())
    assert len(cells) == 1
    assert cells[0].depth == 0
    assert not cells[0].is_partial
    assert cells[0].coverage_ratio == 1.0


def test_fully_outside_mask_has_no_cells() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    assert build_quadtree(mask, options()) == ()


def test_curved_boundary_subdivides_more_deeply() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(mask, (32, 32), 25, 255, -1)
    cells = build_quadtree(mask, options(maximum_depth=7, minimum_size=2))

    assert len(cells) > 4
    assert any(cell.depth >= 3 for cell in cells)
    assert any(cell.is_partial for cell in cells)
    assert any(not cell.is_partial and cell.depth < 3 for cell in cells)


def test_maximum_depth_creates_partial_terminal_cells() -> None:
    mask = np.zeros((32, 32), dtype=np.uint8)
    cv2.circle(mask, (16, 16), 12, 255, -1)
    cells = build_quadtree(mask, options(maximum_depth=1, minimum_size=1))

    assert cells
    assert max(cell.depth for cell in cells) <= 1
    assert any(cell.depth == 1 and cell.is_partial for cell in cells)


def test_partial_cells_use_weighted_area() -> None:
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[2:10, 2:10] = 255
    mask[2:6, 6:10] = 0
    cells = build_quadtree(mask, options(maximum_depth=0, minimum_size=1))

    assert len(cells) == 1
    assert cells[0].is_partial
    assert weighted_cell_pixel_area(cells) == pytest.approx(float(np.count_nonzero(mask)))
