from __future__ import annotations

import cv2
import numpy as np

from size_estimator.domain.models import RectangleCell, UInt8Image
from size_estimator.vision.mask_processing import mask_bounding_box


def build_distance_grid(
    mask: UInt8Image,
    cell_width: int,
    cell_height: int,
    *,
    outside_threshold: float,
    inside_threshold: float,
) -> tuple[RectangleCell, ...]:
    """Cover the mask with a frame-aligned grid whose cell size came from distance."""
    if cell_width <= 0 or cell_height <= 0:
        raise ValueError("Grid cell dimensions must be positive")
    if not 0.0 <= outside_threshold < inside_threshold <= 1.0:
        raise ValueError("Invalid grid coverage thresholds")
    bounds = mask_bounding_box(mask)
    if bounds is None:
        return ()

    binary = np.where(mask > 0, 1, 0).astype(np.uint8)
    integral = cv2.integral(binary, sdepth=cv2.CV_64F)
    frame_height, frame_width = mask.shape
    object_x, object_y, object_width, object_height = bounds
    start_x = (object_x // cell_width) * cell_width
    start_y = (object_y // cell_height) * cell_height
    stop_x = min(object_x + object_width, frame_width)
    stop_y = min(object_y + object_height, frame_height)
    cells: list[RectangleCell] = []

    for y in range(start_y, stop_y, cell_height):
        height = min(cell_height, frame_height - y)
        for x in range(start_x, stop_x, cell_width):
            width = min(cell_width, frame_width - x)
            x2 = x + width
            y2 = y + height
            foreground = integral[y2, x2] - integral[y, x2] - integral[y2, x] + integral[y, x]
            coverage = float(foreground) / float(width * height)
            if coverage <= outside_threshold:
                continue
            cells.append(
                RectangleCell(
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    depth=0,
                    coverage_ratio=coverage,
                    is_partial=coverage < inside_threshold,
                )
            )
    return tuple(cells)
