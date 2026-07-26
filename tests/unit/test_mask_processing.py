from __future__ import annotations

import numpy as np

from size_estimator.vision.mask_processing import (
    clean_binary_mask,
    largest_component,
    mask_bounding_box,
)


def test_largest_component_removes_smaller_region() -> None:
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    mask[10:25, 8:22] = 255

    selected = largest_component(mask)

    assert selected[3, 3] == 0
    assert selected[15, 15] == 255
    assert int(np.count_nonzero(selected)) == 210


def test_clean_binary_mask_closes_single_pixel_hole() -> None:
    mask = np.zeros((21, 21), dtype=np.uint8)
    mask[4:17, 4:17] = 255
    mask[10, 10] = 0

    cleaned = clean_binary_mask(mask, kernel_size=3, opening_iterations=0, closing_iterations=1)

    assert cleaned[10, 10] == 255


def test_mask_bounding_box() -> None:
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[4:12, 7:19] = 255
    assert mask_bounding_box(mask) == (7, 4, 12, 8)
