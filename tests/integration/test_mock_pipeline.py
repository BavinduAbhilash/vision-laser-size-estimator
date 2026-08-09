from __future__ import annotations

import numpy as np

from size_estimator.acquisition.camera import ImageCameraSource
from size_estimator.acquisition.mock_distance_sensor import MockDistanceSensor
from size_estimator.config import MaskConfig, QuadtreeConfig, SerialConfig
from size_estimator.domain.models import CameraIntrinsics, SegmentationResult, UInt8Image
from size_estimator.pipeline.measurement_pipeline import MeasurementPipeline
from size_estimator.vision.mock_segmenter import MockSegmenter


class LowQualityModelSegmenter(MockSegmenter):
    def segment(self, frame: UInt8Image) -> SegmentationResult:
        result = super().segment(frame)
        return SegmentationResult(
            mask=result.mask,
            confidence=0.9,
            class_id=0,
            class_name="object",
            model_source="test-model",
            quality_score=0.1,
        )


def test_complete_mock_pipeline_execution() -> None:
    intrinsics = CameraIntrinsics(
        image_width=320,
        image_height=240,
        fx=500.0,
        fy=500.0,
        cx=160.0,
        cy=120.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error=0.0,
        checkerboard_columns=9,
        checkerboard_rows=6,
        checker_square_size_mm=25.0,
    )
    pipeline = MeasurementPipeline(
        camera=ImageCameraSource(None, 320, 240),
        distance_sensor=MockDistanceSensor(600.0),
        segmenter=MockSegmenter(),
        intrinsics=intrinsics,
        serial_config=SerialConfig(),
        mask_config=MaskConfig(),
        quadtree_config=QuadtreeConfig(
            mode="quadtree",
            target_cell_size_mm=8.0,
            min_pixel_cell_size=2,
            max_pixel_cell_size=64,
            maximum_depth=8,
        ),
    )

    pipeline.open()
    try:
        result = pipeline.process_frame()
    finally:
        pipeline.close()

    assert result.measurement.is_valid
    assert result.measurement.distance_mm == 600.0
    assert result.measurement.estimated_width_mm > 0.0
    assert result.measurement.visible_area_mm2 > 0.0
    assert result.measurement.accepted_quadtree_cells
    assert any(cell.is_partial for cell in result.measurement.accepted_quadtree_cells)
    assert len({cell.depth for cell in result.measurement.accepted_quadtree_cells}) > 1
    assert np.count_nonzero(result.annotated_frame) > 0


def test_low_quality_model_outline_is_kept_while_measurement_is_withheld() -> None:
    intrinsics = CameraIntrinsics(
        image_width=320,
        image_height=240,
        fx=500.0,
        fy=500.0,
        cx=160.0,
        cy=120.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error=0.0,
        checkerboard_columns=9,
        checkerboard_rows=6,
        checker_square_size_mm=25.0,
    )
    pipeline = MeasurementPipeline(
        camera=ImageCameraSource(None, 320, 240),
        distance_sensor=MockDistanceSensor(600.0),
        segmenter=LowQualityModelSegmenter(),
        intrinsics=intrinsics,
        serial_config=SerialConfig(),
        mask_config=MaskConfig(minimum_measurement_quality=0.25),
        quadtree_config=QuadtreeConfig(),
    )

    pipeline.open()
    try:
        result = pipeline.process_frame()
    finally:
        pipeline.close()

    assert np.count_nonzero(result.segmentation.mask) > 0
    assert not result.measurement.is_valid
    assert result.measurement.mask_pixel_count == 0
    assert any("outline is shown" in warning.lower() for warning in result.measurement.warnings)
    assert np.count_nonzero(result.annotated_frame) > 0
