from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from size_estimator.domain.models import CameraIntrinsics


def calibrate_from_images(
    image_paths: Sequence[Path],
    checkerboard_columns: int,
    checkerboard_rows: int,
    square_size_mm: float,
) -> CameraIntrinsics:
    if not image_paths:
        raise ValueError("At least one checkerboard image is required")

    pattern_size = (checkerboard_columns, checkerboard_rows)
    object_template = np.zeros((checkerboard_rows * checkerboard_columns, 3), np.float32)
    object_template[:, :2] = np.mgrid[0:checkerboard_columns, 0:checkerboard_rows].T.reshape(-1, 2)
    object_template *= square_size_mm

    object_points: list[Any] = []
    image_points: list[Any] = []
    image_size: tuple[int, int] | None = None

    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to read calibration image: {path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = (gray.shape[1], gray.shape[0])
        if image_size is not None and current_size != image_size:
            raise ValueError("All calibration images must have the same dimensions")
        image_size = current_size
        found, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not found:
            continue
        refined = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        object_points.append(object_template.copy())
        image_points.append(np.asarray(refined, dtype=np.float32))

    if image_size is None or len(object_points) < 3:
        raise ValueError("At least three usable checkerboard images are required")

    initial_camera_matrix = np.zeros((3, 3), dtype=np.float64)
    initial_distortion = np.zeros((5, 1), dtype=np.float64)
    rms, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        initial_camera_matrix,
        initial_distortion,
    )
    return CameraIntrinsics(
        image_width=image_size[0],
        image_height=image_size[1],
        fx=float(camera_matrix[0, 0]),
        fy=float(camera_matrix[1, 1]),
        cx=float(camera_matrix[0, 2]),
        cy=float(camera_matrix[1, 2]),
        distortion_coefficients=tuple(float(value) for value in distortion.ravel()),
        reprojection_error=float(rms),
        checkerboard_columns=checkerboard_columns,
        checkerboard_rows=checkerboard_rows,
        checker_square_size_mm=square_size_mm,
    )


def save_calibration(intrinsics: CameraIntrinsics, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_width": intrinsics.image_width,
        "image_height": intrinsics.image_height,
        "fx": intrinsics.fx,
        "fy": intrinsics.fy,
        "cx": intrinsics.cx,
        "cy": intrinsics.cy,
        "distortion_coefficients": list(intrinsics.distortion_coefficients),
        "reprojection_error": intrinsics.reprojection_error,
        "checkerboard_columns": intrinsics.checkerboard_columns,
        "checkerboard_rows": intrinsics.checkerboard_rows,
        "checker_square_size_mm": intrinsics.checker_square_size_mm,
        "laser_distance_offset_mm": intrinsics.laser_distance_offset_mm,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
