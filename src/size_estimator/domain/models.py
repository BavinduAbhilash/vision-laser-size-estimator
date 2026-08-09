from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

UInt8Image = NDArray[np.uint8]
Float64Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_coefficients: tuple[float, ...]
    reprojection_error: float
    checkerboard_columns: int
    checkerboard_rows: int
    checker_square_size_mm: float
    laser_distance_offset_mm: float = 0.0

    @property
    def camera_matrix(self) -> Float64Array:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def distortion_array(self) -> Float64Array:
        return np.asarray(self.distortion_coefficients, dtype=np.float64)

    def scaled_to(self, image_width: int, image_height: int) -> CameraIntrinsics:
        """Scale intrinsics for a resized frame from the same calibrated camera."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Image dimensions must be positive")
        scale_x = image_width / self.image_width
        scale_y = image_height / self.image_height
        return CameraIntrinsics(
            image_width=image_width,
            image_height=image_height,
            fx=self.fx * scale_x,
            fy=self.fy * scale_y,
            cx=self.cx * scale_x,
            cy=self.cy * scale_y,
            distortion_coefficients=self.distortion_coefficients,
            reprojection_error=self.reprojection_error,
            checkerboard_columns=self.checkerboard_columns,
            checkerboard_rows=self.checkerboard_rows,
            checker_square_size_mm=self.checker_square_size_mm,
            laser_distance_offset_mm=self.laser_distance_offset_mm,
        )


@dataclass(frozen=True, slots=True)
class DistanceReading:
    timestamp: datetime
    distance_mm: float
    is_stale: bool = False
    is_valid: bool = True
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    mask: UInt8Image
    confidence: float
    class_id: int | None = None
    class_name: str | None = None
    model_source: str = "unknown"
    quality_score: float = 0.0
    selection_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RectangleCell:
    x: int
    y: int
    width: int
    height: int
    depth: int
    coverage_ratio: float
    is_partial: bool

    @property
    def weighted_pixel_area(self) -> float:
        return self.width * self.height * self.coverage_ratio


@dataclass(frozen=True, slots=True)
class MeasurementResult:
    timestamp: datetime
    distance_mm: float
    estimated_width_mm: float
    estimated_height_mm: float
    visible_area_mm2: float
    quadtree_area_mm2: float
    mask_pixel_count: int
    segmentation_confidence: float
    accepted_quadtree_cells: tuple[RectangleCell, ...]
    warnings: tuple[str, ...]
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "distance_mm": self.distance_mm,
            "estimated_width_mm": self.estimated_width_mm,
            "estimated_height_mm": self.estimated_height_mm,
            "visible_area_mm2": self.visible_area_mm2,
            "quadtree_area_mm2": self.quadtree_area_mm2,
            "mask_pixel_count": self.mask_pixel_count,
            "segmentation_confidence": self.segmentation_confidence,
            "accepted_quadtree_cells": [
                {
                    "x": cell.x,
                    "y": cell.y,
                    "width": cell.width,
                    "height": cell.height,
                    "depth": cell.depth,
                    "coverage_ratio": cell.coverage_ratio,
                    "is_partial": cell.is_partial,
                }
                for cell in self.accepted_quadtree_cells
            ],
            "warnings": list(self.warnings),
            "is_valid": self.is_valid,
        }


@dataclass(frozen=True, slots=True)
class PipelineFrameResult:
    source_frame: UInt8Image
    undistorted_frame: UInt8Image
    annotated_frame: UInt8Image
    distance: DistanceReading
    segmentation: SegmentationResult
    measurement: MeasurementResult
