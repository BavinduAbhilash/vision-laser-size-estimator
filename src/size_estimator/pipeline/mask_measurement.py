from __future__ import annotations

from datetime import UTC, datetime

from size_estimator.config import QuadtreeConfig
from size_estimator.domain.models import CameraIntrinsics, MeasurementResult, UInt8Image
from size_estimator.geometry.grid import build_distance_grid
from size_estimator.geometry.projection import mask_area_to_mm2, physical_cell_size_to_pixels
from size_estimator.geometry.quadtree import (
    QuadtreeOptions,
    build_quadtree,
    weighted_cell_pixel_area,
)
from size_estimator.geometry.size_estimator import EmptyMaskError, measure_mask


def measure_segmented_mask(
    mask: UInt8Image,
    distance_mm: float,
    confidence: float,
    intrinsics: CameraIntrinsics,
    grid_config: QuadtreeConfig,
    warnings: tuple[str, ...] = (),
) -> MeasurementResult:
    """Turn a segmentation mask and external distance into a physical measurement."""
    try:
        mask_measurement = measure_mask(mask, distance_mm, intrinsics)
    except EmptyMaskError:
        return invalid_measurement(
            distance_mm,
            confidence,
            (*warnings, "No object was present in the segmentation mask."),
        )

    cell_width, cell_height = physical_cell_size_to_pixels(
        grid_config.target_cell_size_mm,
        distance_mm,
        intrinsics,
        grid_config.min_pixel_cell_size,
        grid_config.max_pixel_cell_size,
    )
    if grid_config.mode == "grid":
        cells = build_distance_grid(
            mask,
            cell_width,
            cell_height,
            outside_threshold=grid_config.outside_threshold,
            inside_threshold=grid_config.inside_threshold,
        )
    else:
        cells = build_quadtree(
            mask,
            QuadtreeOptions(
                minimum_cell_width=cell_width,
                minimum_cell_height=cell_height,
                maximum_depth=grid_config.maximum_depth,
                outside_threshold=grid_config.outside_threshold,
                inside_threshold=grid_config.inside_threshold,
            ),
        )

    cell_area_mm2 = mask_area_to_mm2(
        weighted_cell_pixel_area(cells),
        distance_mm,
        intrinsics.fx,
        intrinsics.fy,
    )
    measurement_warnings = list(warnings)
    relative_area_error = abs(cell_area_mm2 - mask_measurement.area_mm2) / mask_measurement.area_mm2
    if relative_area_error > 0.1:
        measurement_warnings.append("Grid area differs from mask area by more than 10 percent.")

    return MeasurementResult(
        timestamp=datetime.now(UTC),
        distance_mm=distance_mm,
        estimated_width_mm=mask_measurement.width_mm,
        estimated_height_mm=mask_measurement.height_mm,
        visible_area_mm2=mask_measurement.area_mm2,
        quadtree_area_mm2=cell_area_mm2,
        mask_pixel_count=mask_measurement.pixel_count,
        segmentation_confidence=confidence,
        accepted_quadtree_cells=cells,
        warnings=tuple(measurement_warnings),
        is_valid=True,
    )


def invalid_measurement(
    distance_mm: float,
    confidence: float,
    warnings: tuple[str, ...],
) -> MeasurementResult:
    return MeasurementResult(
        timestamp=datetime.now(UTC),
        distance_mm=distance_mm,
        estimated_width_mm=0.0,
        estimated_height_mm=0.0,
        visible_area_mm2=0.0,
        quadtree_area_mm2=0.0,
        mask_pixel_count=0,
        segmentation_confidence=confidence,
        accepted_quadtree_cells=(),
        warnings=warnings,
        is_valid=False,
    )
