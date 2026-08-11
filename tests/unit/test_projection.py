from __future__ import annotations

import pytest

from size_estimator.domain.models import CameraIntrinsics
from size_estimator.geometry.projection import (
    mask_area_to_mm2,
    physical_cell_size_to_pixels,
    pixel_height_to_mm,
    pixel_width_to_mm,
)


def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        image_width=640,
        image_height=480,
        fx=800.0,
        fy=1000.0,
        cx=320.0,
        cy=240.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error=0.1,
        checkerboard_columns=9,
        checkerboard_rows=6,
        checker_square_size_mm=25.0,
    )


def test_pixel_dimensions_convert_to_millimetres() -> None:
    assert pixel_width_to_mm(200, 400, 800) == pytest.approx(100.0)
    assert pixel_height_to_mm(250, 400, 1000) == pytest.approx(100.0)


def test_mask_area_projects_to_square_millimetres() -> None:
    assert mask_area_to_mm2(2000, 500, 1000, 500) == pytest.approx(1000.0)


@pytest.mark.parametrize("distance", [0.0, -10.0])
def test_non_positive_distance_is_rejected(distance: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        pixel_width_to_mm(100, distance, 800)


def test_physical_cell_size_is_clamped() -> None:
    assert physical_cell_size_to_pixels(10.0, 1000.0, intrinsics(), 10, 50) == (10, 10)
    assert physical_cell_size_to_pixels(100.0, 100.0, intrinsics(), 2, 50) == (50, 50)


def test_cell_pixel_dimensions_decrease_as_distance_increases() -> None:
    near_width, near_height = physical_cell_size_to_pixels(12.0, 400.0, intrinsics(), 1, 100)
    far_width, far_height = physical_cell_size_to_pixels(12.0, 1600.0, intrinsics(), 1, 100)

    assert far_width < near_width
    assert far_height < near_height
    assert pixel_width_to_mm(near_width, 400.0, intrinsics().fx) == pytest.approx(12.0)
    assert pixel_width_to_mm(far_width, 1600.0, intrinsics().fx) == pytest.approx(12.0)


def test_one_centimetre_to_ten_metre_operating_range_uses_safe_clamps() -> None:
    assert physical_cell_size_to_pixels(12.0, 10.0, intrinsics(), 3, 96) == (96, 96)
    assert physical_cell_size_to_pixels(12.0, 10_000.0, intrinsics(), 3, 96) == (3, 3)


def test_intrinsics_scale_with_resized_camera_frame() -> None:
    scaled = intrinsics().scaled_to(320, 240)

    assert scaled.image_width == 320
    assert scaled.image_height == 240
    assert scaled.fx == 400.0
    assert scaled.fy == 500.0
    assert scaled.cx == 160.0
    assert scaled.cy == 120.0
