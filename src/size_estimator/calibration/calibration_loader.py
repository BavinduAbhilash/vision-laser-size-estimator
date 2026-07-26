from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from size_estimator.domain.models import CameraIntrinsics


class CalibrationError(RuntimeError):
    """Raised when calibration is absent or invalid."""


def load_calibration(path: Path) -> CameraIntrinsics:
    if not path.is_file():
        raise CalibrationError(f"Calibration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise CalibrationError(f"Calibration root must be a mapping: {path}")

    try:
        intrinsics = _from_mapping(raw)
    except (KeyError, TypeError, ValueError) as error:
        raise CalibrationError(f"Invalid calibration file {path}: {error}") from error

    if intrinsics.fx <= 0.0 or intrinsics.fy <= 0.0:
        raise CalibrationError("Calibration focal lengths must be positive")
    if intrinsics.image_width <= 0 or intrinsics.image_height <= 0:
        raise CalibrationError("Calibration image dimensions must be positive")
    if len(intrinsics.distortion_coefficients) not in {4, 5, 8, 12, 14}:
        raise CalibrationError("Unexpected number of distortion coefficients")
    return intrinsics


def _from_mapping(raw: dict[str, Any]) -> CameraIntrinsics:
    return CameraIntrinsics(
        image_width=int(raw["image_width"]),
        image_height=int(raw["image_height"]),
        fx=float(raw["fx"]),
        fy=float(raw["fy"]),
        cx=float(raw["cx"]),
        cy=float(raw["cy"]),
        distortion_coefficients=tuple(float(value) for value in raw["distortion_coefficients"]),
        reprojection_error=float(raw["reprojection_error"]),
        checkerboard_columns=int(raw["checkerboard_columns"]),
        checkerboard_rows=int(raw["checkerboard_rows"]),
        checker_square_size_mm=float(raw["checker_square_size_mm"]),
        laser_distance_offset_mm=float(raw.get("laser_distance_offset_mm", 0.0)),
    )
