from __future__ import annotations

import math

import cv2
import numpy as np

from size_estimator.acquisition.camera import CameraError
from size_estimator.config import SimulatedCameraConfig
from size_estimator.domain.models import CameraIntrinsics, UInt8Image
from size_estimator.simulation.world import SimulationWorld


class SimulatedCameraSource:
    """Calibrated synthetic camera with deterministic optical and transport faults."""

    def __init__(
        self,
        world: SimulationWorld,
        intrinsics: CameraIntrinsics,
        config: SimulatedCameraConfig,
        seed: int,
    ) -> None:
        self._world = world
        self._intrinsics = intrinsics
        self._config = config
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._frame_index = 0
        self._is_open = False
        self._last_distance_mm = world.distance_mm(0.0)

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def last_distance_mm(self) -> float:
        return self._last_distance_mm

    def open(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._frame_index = 0
        self._is_open = True

    def read_frame(self) -> UInt8Image:
        if not self._is_open:
            raise CameraError("Simulated camera is not open")
        self._frame_index += 1
        self._last_distance_mm = self._world.distance_mm()
        dropout_interval = self._config.dropout_every_n_frames
        if dropout_interval and self._frame_index % dropout_interval == 0:
            raise CameraError(f"Injected camera dropout at frame {self._frame_index}")
        return self._render_frame(self._last_distance_mm)

    def close(self) -> None:
        self._is_open = False

    def _render_frame(self, distance_mm: float) -> UInt8Image:
        width = self._intrinsics.image_width
        height = self._intrinsics.image_height
        horizontal_gradient = np.linspace(0.0, 18.0, width, dtype=np.float32)
        frame_float = np.empty((height, width, 3), dtype=np.float32)
        frame_float[:, :, 0] = 24.0 + horizontal_gradient
        frame_float[:, :, 1] = 27.0 + horizontal_gradient * 0.7
        frame_float[:, :, 2] = 31.0 + horizontal_gradient * 0.4

        phase = 2.0 * math.pi * self._frame_index / self._config.motion_period_frames
        center_x = round(width / 2 + width * self._config.motion_fraction * math.sin(phase))
        center_y = round(height / 2 + height * self._config.motion_fraction * math.cos(phase))
        object_width_pixels = min(
            max(round(self._config.object_width_mm * self._intrinsics.fx / distance_mm), 8),
            max(width - 8, 8),
        )
        object_height_pixels = min(
            max(round(self._config.object_height_mm * self._intrinsics.fy / distance_mm), 8),
            max(height - 8, 8),
        )
        axes = (max(object_width_pixels // 2, 4), max(object_height_pixels // 2, 4))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(mask, (center_x, center_y), axes, -6.0, 0.0, 360.0, 255, -1)
        notch_radius = max(2, min(axes) // 7)
        cv2.circle(
            mask,
            (center_x + axes[0] - notch_radius // 2, center_y - axes[1] // 3),
            notch_radius,
            255,
            -1,
        )
        frame_float[mask > 0] = (66.0, 204.0, 112.0)

        exposure = 1.0 + self._config.exposure_jitter_fraction * math.sin(phase * 0.71)
        frame_float *= exposure
        if self._config.gaussian_noise_std > 0.0:
            frame_float += self._rng.normal(
                0.0,
                self._config.gaussian_noise_std,
                size=frame_float.shape,
            )
        frame = np.clip(frame_float, 0.0, 255.0).astype(np.uint8)
        if self._config.blur_kernel_size > 1:
            kernel = self._config.blur_kernel_size
            frame = np.asarray(cv2.GaussianBlur(frame, (kernel, kernel), 0.0), dtype=np.uint8)

        cv2.circle(frame, (center_x, center_y), 2, (40, 40, 245), -1)
        return frame
