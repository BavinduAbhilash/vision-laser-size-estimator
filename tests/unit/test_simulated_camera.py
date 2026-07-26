from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from size_estimator.acquisition.camera import CameraError
from size_estimator.config import DistanceProfileConfig, SimulatedCameraConfig
from size_estimator.domain.models import CameraIntrinsics
from size_estimator.simulation.simulated_camera import SimulatedCameraSource
from size_estimator.simulation.world import SimulationWorld
from size_estimator.vision.mask_processing import mask_bounding_box
from size_estimator.vision.mock_segmenter import MockSegmenter


def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        image_width=320,
        image_height=240,
        fx=400.0,
        fy=400.0,
        cx=160.0,
        cy=120.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error=0.0,
        checkerboard_columns=9,
        checkerboard_rows=6,
        checker_square_size_mm=25.0,
    )


def camera_config(**updates: Any) -> SimulatedCameraConfig:
    return SimulatedCameraConfig(
        object_width_mm=200.0,
        object_height_mm=120.0,
        gaussian_noise_std=0.0,
        exposure_jitter_fraction=0.0,
        blur_kernel_size=1,
        motion_fraction=0.0,
        **updates,
    )


def segmented_width(distance_mm: float) -> int:
    world = SimulationWorld(DistanceProfileConfig(base_distance_mm=distance_mm))
    camera = SimulatedCameraSource(world, intrinsics(), camera_config(), seed=1)
    segmenter = MockSegmenter()
    camera.open()
    segmenter.load()
    try:
        mask = segmenter.segment(camera.read_frame()).mask
    finally:
        camera.close()
    bounds = mask_bounding_box(mask)
    assert bounds is not None
    return bounds[2]


def test_simulated_camera_scales_object_with_distance() -> None:
    near_width = segmented_width(500.0)
    far_width = segmented_width(1000.0)
    assert near_width / far_width == pytest.approx(2.0, rel=0.08)


def test_simulated_camera_is_repeatable_after_reopen() -> None:
    world = SimulationWorld(DistanceProfileConfig(base_distance_mm=600.0))
    camera = SimulatedCameraSource(world, intrinsics(), camera_config(), seed=42)
    camera.open()
    first = camera.read_frame()
    camera.close()
    camera.open()
    second = camera.read_frame()
    camera.close()
    assert np.array_equal(first, second)


def test_simulated_camera_injects_scheduled_dropout() -> None:
    world = SimulationWorld(DistanceProfileConfig(base_distance_mm=600.0))
    camera = SimulatedCameraSource(
        world,
        intrinsics(),
        camera_config(dropout_every_n_frames=2),
        seed=1,
    )
    camera.open()
    camera.read_frame()
    with pytest.raises(CameraError, match="frame 2"):
        camera.read_frame()
    camera.close()
