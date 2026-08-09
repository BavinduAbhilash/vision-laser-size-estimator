from __future__ import annotations

import math
from typing import cast

import cv2
import numpy as np

from size_estimator.acquisition.synchronizer import MeasurementSynchronizer
from size_estimator.config import MaskConfig, QuadtreeConfig, SerialConfig
from size_estimator.domain.interfaces import CameraSource, DistanceSensor, ObjectSegmenter
from size_estimator.domain.models import (
    CameraIntrinsics,
    PipelineFrameResult,
    SegmentationResult,
    UInt8Image,
)
from size_estimator.pipeline.mask_measurement import (
    invalid_measurement,
    measure_segmented_mask,
)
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
            measurement = invalid_measurement(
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
            model_source=raw_segmentation.model_source,
            quality_score=raw_segmentation.quality_score,
            selection_reason=raw_segmentation.selection_reason,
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
        measurement_mask = mask
        if (
            segmentation.model_source != "unknown"
            and segmentation.quality_score < self._mask_config.minimum_measurement_quality
        ):
            measurement_mask = np.zeros_like(mask)
            warnings.append(
                "Object outline is shown, but physical measurement was withheld because "
                "mask quality is below the configured quality gate threshold."
            )
        measurement = measure_segmented_mask(
            measurement_mask,
            distance_mm,
            segmentation.confidence,
            intrinsics,
            self._quadtree_config,
            warnings=tuple(warnings),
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
