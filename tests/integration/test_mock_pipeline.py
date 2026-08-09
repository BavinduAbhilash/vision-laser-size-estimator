from __future__ import annotations

import numpy as np

from size_estimator.acquisition.camera import ImageCameraSource
from size_estimator.acquisition.mock_distance_sensor import MockDistanceSensor
from size_estimator.config import MaskConfig, QuadtreeConfig, SerialConfig
from size_estimator.domain.models import CameraIntrinsics
from size_estimator.pipeline.measurement_pipeline import MeasurementPipeline
from size_estimator.vision.mock_segmenter import MockSegmenter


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
