from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from size_estimator.domain.models import RectangleCell, UInt8Image
from size_estimator.vision.mask_processing import mask_bounding_box


@dataclass(frozen=True, slots=True)
class QuadtreeOptions:
    minimum_cell_width: int
    minimum_cell_height: int
    maximum_depth: int
    outside_threshold: float
    inside_threshold: float


def build_quadtree(mask: UInt8Image, options: QuadtreeOptions) -> tuple[RectangleCell, ...]:
    bounds = mask_bounding_box(mask)
    if bounds is None:
        return ()
    if options.minimum_cell_width < 1 or options.minimum_cell_height < 1:
        raise ValueError("Minimum cell dimensions must be positive")
    if not 0.0 <= options.outside_threshold < options.inside_threshold <= 1.0:
        raise ValueError("Invalid quadtree coverage thresholds")

    binary = np.where(mask > 0, 1, 0).astype(np.uint8)
    integral = cv2.integral(binary, sdepth=cv2.CV_64F)
    accepted: list[RectangleCell] = []

    def coverage(x: int, y: int, width: int, height: int) -> float:
        x2 = x + width
        y2 = y + height
        total = integral[y2, x2] - integral[y, x2] - integral[y2, x] + integral[y, x]
        return float(total) / float(width * height)

    def visit(x: int, y: int, width: int, height: int, depth: int) -> None:
        ratio = coverage(x, y, width, height)
        if ratio <= options.outside_threshold:
            return
        if ratio >= options.inside_threshold:
            accepted.append(RectangleCell(x, y, width, height, depth, ratio, is_partial=False))
            return

        at_limit = (
            depth >= options.maximum_depth
            or width <= options.minimum_cell_width
            or height <= options.minimum_cell_height
        )
        if at_limit:
            accepted.append(RectangleCell(x, y, width, height, depth, ratio, is_partial=True))
            return

        left_width = width // 2
        right_width = width - left_width
        top_height = height // 2
        bottom_height = height - top_height
        visit(x, y, left_width, top_height, depth + 1)
        visit(x + left_width, y, right_width, top_height, depth + 1)
        visit(x, y + top_height, left_width, bottom_height, depth + 1)
        visit(x + left_width, y + top_height, right_width, bottom_height, depth + 1)

    visit(*bounds, depth=0)
    return tuple(accepted)


def weighted_cell_pixel_area(cells: tuple[RectangleCell, ...]) -> float:
    return sum(cell.weighted_pixel_area for cell in cells)
