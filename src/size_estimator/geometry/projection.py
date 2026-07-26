from __future__ import annotations

from size_estimator.domain.models import CameraIntrinsics


def validate_distance(distance_mm: float) -> None:
    if distance_mm <= 0.0:
        raise ValueError("distance_mm must be positive")


def pixel_width_to_mm(pixel_width: float, distance_mm: float, fx: float) -> float:
    validate_distance(distance_mm)
    if fx <= 0.0:
        raise ValueError("fx must be positive")
    return pixel_width * distance_mm / fx


def pixel_height_to_mm(pixel_height: float, distance_mm: float, fy: float) -> float:
    validate_distance(distance_mm)
    if fy <= 0.0:
        raise ValueError("fy must be positive")
    return pixel_height * distance_mm / fy


def mask_area_to_mm2(
    mask_pixel_count: float,
    distance_mm: float,
    fx: float,
    fy: float,
) -> float:
    validate_distance(distance_mm)
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("Focal lengths must be positive")
    return mask_pixel_count * distance_mm**2 / (fx * fy)


def physical_cell_size_to_pixels(
    target_cell_size_mm: float,
    distance_mm: float,
    intrinsics: CameraIntrinsics,
    minimum_pixels: int,
    maximum_pixels: int,
) -> tuple[int, int]:
    validate_distance(distance_mm)
    if target_cell_size_mm <= 0.0:
        raise ValueError("target_cell_size_mm must be positive")
    if minimum_pixels <= 0 or maximum_pixels < minimum_pixels:
        raise ValueError("Invalid pixel-size clamps")
    raw_x = round(target_cell_size_mm * intrinsics.fx / distance_mm)
    raw_y = round(target_cell_size_mm * intrinsics.fy / distance_mm)
    return (
        min(max(raw_x, minimum_pixels), maximum_pixels),
        min(max(raw_y, minimum_pixels), maximum_pixels),
    )
