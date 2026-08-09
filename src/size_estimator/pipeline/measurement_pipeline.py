from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import cast

import cv2
import numpy as np

from size_estimator.acquisition.synchronizer import MeasurementSynchronizer
from size_estimator.config import MaskConfig, QuadtreeConfig, SerialConfig
from size_estimator.domain.interfaces import CameraSource, DistanceSensor, ObjectSegmenter
from size_estimator.domain.models import (
    CameraIntrinsics,
    MeasurementResult,
    PipelineFrameResult,
    SegmentationResult,
    UInt8Image,
)
from size_estimator.geometry.grid import build_distance_grid
from size_estimator.geometry.projection import mask_area_to_mm2, physical_cell_size_to_pixels
from size_estimator.geometry.quadtree import (
    QuadtreeOptions,
    build_quadtree,
    weighted_cell_pixel_area,
)
from size_estimator.geometry.size_estimator import EmptyMaskError, measure_mask
from size_estimator.vision.mask_processing import clean_binary_mask, largest_component
from size_estimator.visualization.overlay import draw_measurement_overlay


class MeasurementPipeline:
    def __init__(
        self,
        camera: CameraSource,
        distance_sensor: DistanceSensor,
        segmenter: ObjectSegmenter,
        intrinsics: CameraIntrinsics,
        serial_config: SerialConfig,
        mask_config: MaskConfig,
        quadtree_config: QuadtreeConfig,
    ) -> None:
        self._camera = camera
        self._distance_sensor = distance_sensor
        self._segmenter = segmenter
        self._intrinsics = intrinsics
        self._serial_config = serial_config
        self._mask_config = mask_config
        self._quadtree_config = quadtree_config
        self._synchronizer = MeasurementSynchronizer(camera, distance_sensor)

    def open(self) -> None:
        self._camera.open()
        try:
            self._distance_sensor.open()
            self._segmenter.load()
        except (OSError, RuntimeError, ValueError):
            self._camera.close()
            self._distance_sensor.close()
            raise

    def close(self) -> None:
        self._camera.close()
        self._distance_sensor.close()

    def process_frame(self) -> PipelineFrameResult:
        sample = self._synchronizer.acquire()
        frame = sample.frame
        distance = sample.distance
        intrinsics = self._intrinsics.scaled_to(frame.shape[1], frame.shape[0])
        undistorted = cast(
            UInt8Image,
            cv2.undistort(
                frame,
                intrinsics.camera_matrix,
                intrinsics.distortion_array,
            ),
        )

        distance_mm = distance.distance_mm + self._intrinsics.laser_distance_offset_mm
        distance_is_valid = (
            distance.is_valid
            and not distance.is_stale
            and math.isfinite(distance_mm)
            and self._serial_config.min_distance_mm
            <= distance_mm
            <= self._serial_config.max_distance_mm
        )
        if not distance_is_valid:
            empty = np.zeros(undistorted.shape[:2], dtype=np.uint8)
            segmentation = SegmentationResult(mask=empty, confidence=0.0)
            measurement = self._invalid_measurement(
                distance_mm=distance_mm,
                confidence=0.0,
                warnings=(*distance.warnings, "Distance is stale or outside the configured range."),
            )
            annotated = draw_measurement_overlay(undistorted, empty, measurement)
            return PipelineFrameResult(
                source_frame=frame,
                undistorted_frame=undistorted,
                annotated_frame=annotated,
                distance=distance,
                segmentation=segmentation,
                measurement=measurement,
            )

        raw_segmentation = self._segmenter.segment(undistorted)
        mask = clean_binary_mask(
            raw_segmentation.mask,
            self._mask_config.morphology_kernel_size,
            self._mask_config.opening_iterations,
            self._mask_config.closing_iterations,
        )
        mask = largest_component(mask)
        segmentation = SegmentationResult(
            mask=mask,
            confidence=raw_segmentation.confidence,
            class_id=raw_segmentation.class_id,
            class_name=raw_segmentation.class_name,
        )

        try:
            mask_measurement = measure_mask(mask, distance_mm, intrinsics)
        except EmptyMaskError:
            measurement = self._invalid_measurement(
                distance_mm=distance_mm,
                confidence=segmentation.confidence,
                warnings=("No object was present in the segmentation mask.",),
            )
            annotated = draw_measurement_overlay(undistorted, mask, measurement)
            return PipelineFrameResult(
                source_frame=frame,
                undistorted_frame=undistorted,
                annotated_frame=annotated,
                distance=distance,
                segmentation=segmentation,
                measurement=measurement,
            )

        minimum_width, minimum_height = physical_cell_size_to_pixels(
            self._quadtree_config.target_cell_size_mm,
            distance_mm,
            intrinsics,
            self._quadtree_config.min_pixel_cell_size,
            self._quadtree_config.max_pixel_cell_size,
        )
        if self._quadtree_config.mode == "grid":
            cells = build_distance_grid(
                mask,
                minimum_width,
                minimum_height,
                outside_threshold=self._quadtree_config.outside_threshold,
                inside_threshold=self._quadtree_config.inside_threshold,
            )
        else:
            cells = build_quadtree(
                mask,
                QuadtreeOptions(
                    minimum_cell_width=minimum_width,
                    minimum_cell_height=minimum_height,
                    maximum_depth=self._quadtree_config.maximum_depth,
                    outside_threshold=self._quadtree_config.outside_threshold,
                    inside_threshold=self._quadtree_config.inside_threshold,
                ),
            )
        quadtree_area = mask_area_to_mm2(
            weighted_cell_pixel_area(cells),
            distance_mm,
            intrinsics.fx,
            intrinsics.fy,
        )

        warnings = list(distance.warnings)
        if (
            frame.shape[1] != self._intrinsics.image_width
            or frame.shape[0] != self._intrinsics.image_height
        ):
            warnings.append("Camera intrinsics were scaled to the input image dimensions.")
            calibrated_aspect = self._intrinsics.image_width / self._intrinsics.image_height
            frame_aspect = frame.shape[1] / frame.shape[0]
            if abs(frame_aspect - calibrated_aspect) / calibrated_aspect > 0.01:
                warnings.append(
                    "Input aspect ratio differs from calibration; physical dimensions "
                    "are unreliable."
                )
        relative_area_error = (
            abs(quadtree_area - mask_measurement.area_mm2) / mask_measurement.area_mm2
        )
        if relative_area_error > 0.1:
            warnings.append("Quadtree area differs from mask area by more than 10 percent.")

        measurement = MeasurementResult(
            timestamp=datetime.now(UTC),
            distance_mm=distance_mm,
            estimated_width_mm=mask_measurement.width_mm,
            estimated_height_mm=mask_measurement.height_mm,
            visible_area_mm2=mask_measurement.area_mm2,
            quadtree_area_mm2=quadtree_area,
            mask_pixel_count=mask_measurement.pixel_count,
            segmentation_confidence=segmentation.confidence,
            accepted_quadtree_cells=cells,
            warnings=tuple(warnings),
            is_valid=True,
        )
        annotated = draw_measurement_overlay(undistorted, mask, measurement)
        return PipelineFrameResult(
            source_frame=frame,
            undistorted_frame=undistorted,
            annotated_frame=annotated,
            distance=distance,
            segmentation=segmentation,
            measurement=measurement,
        )

    @staticmethod
    def _invalid_measurement(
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
