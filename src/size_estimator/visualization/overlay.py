from __future__ import annotations

from typing import cast

import cv2
import numpy as np

from size_estimator.domain.models import MeasurementResult, UInt8Image


def draw_measurement_overlay(
    frame: UInt8Image,
    mask: UInt8Image,
    measurement: MeasurementResult,
) -> UInt8Image:
    annotated = frame.copy()
    color_layer = annotated.copy()
    color_layer[mask > 0] = (48, 175, 92)
    annotated = cast(
        UInt8Image,
        cv2.addWeighted(color_layer, 0.28, annotated, 0.72, 0.0),
    )

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(annotated, contours, -1, (64, 235, 135), 2)

    for cell in measurement.accepted_quadtree_cells:
        color = (46, 180, 255) if cell.is_partial else (235, 190, 70)
        cv2.rectangle(
            annotated,
            (cell.x, cell.y),
            (cell.x + cell.width, cell.y + cell.height),
            color,
            1,
        )

    lines = [
        f"Distance: {measurement.distance_mm / 1000.0:.3f} m",
        f"Width x height: {measurement.estimated_width_mm:.1f} x "
        f"{measurement.estimated_height_mm:.1f} mm",
        f"Mask area: {measurement.visible_area_mm2:.1f} mm^2",
        f"Cell area: {measurement.quadtree_area_mm2:.1f} mm^2",
        f"Cells: {len(measurement.accepted_quadtree_cells)}",
    ]
    if not measurement.is_valid:
        lines.append("INVALID MEASUREMENT")

    panel_width = min(max(390, annotated.shape[1] // 3), annotated.shape[1])
    panel_height = min(28 + 26 * len(lines), annotated.shape[0])
    panel = annotated[:panel_height, :panel_width]
    dark = np.zeros_like(panel)
    annotated[:panel_height, :panel_width] = cv2.addWeighted(panel, 0.35, dark, 0.65, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(
            annotated,
            line,
            (14, 28 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (238, 242, 245),
            1,
            cv2.LINE_AA,
        )
    return np.asarray(annotated, dtype=np.uint8)
