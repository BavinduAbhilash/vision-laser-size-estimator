from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from size_estimator.calibration.calibration_loader import CalibrationError, load_calibration
from size_estimator.domain.models import CameraIntrinsics
from size_estimator.geometry.size_estimator import EmptyMaskError, measure_mask


def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        image_width=100,
        image_height=80,
        fx=500.0,
        fy=400.0,
        cx=50.0,
        cy=40.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error=0.0,
        checkerboard_columns=9,
        checkerboard_rows=6,
        checker_square_size_mm=25.0,
    )


def test_measure_mask_uses_bbox_and_pixel_count() -> None:
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[10:30, 15:55] = 255

    result = measure_mask(mask, distance_mm=1000.0, intrinsics=intrinsics())

    assert result.pixel_width == 40
    assert result.pixel_height == 20
    assert result.pixel_count == 800
    assert result.width_mm == pytest.approx(80.0)
    assert result.height_mm == pytest.approx(50.0)
    assert result.area_mm2 == pytest.approx(4000.0)


def test_empty_mask_is_rejected() -> None:
    with pytest.raises(EmptyMaskError):
        measure_mask(np.zeros((10, 10), dtype=np.uint8), 500.0, intrinsics())


def test_missing_calibration_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError, match="not found"):
        load_calibration(tmp_path / "missing.yaml")
