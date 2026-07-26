from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from size_estimator.domain.models import UInt8Image


class CameraError(RuntimeError):
    """Raised when a camera source cannot provide a frame."""


class OpenCVCameraSource:
    def __init__(self, source: int | str, width: int, height: int) -> None:
        self._source = source
        self._width = width
        self._height = height
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        capture = cv2.VideoCapture(self._source)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        if not capture.isOpened():
            capture.release()
            raise CameraError(f"Unable to open camera or video source: {self._source}")
        self._capture = capture

    def read_frame(self) -> UInt8Image:
        if self._capture is None:
            raise CameraError("Camera source is not open")
        success, frame = self._capture.read()
        if not success or frame is None:
            raise CameraError("Camera source did not return a frame")
        return np.asarray(frame, dtype=np.uint8)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class ImageCameraSource:
    """Repeatable image source; generates a synthetic object when no path is supplied."""

    def __init__(self, image_path: Path | None, width: int, height: int) -> None:
        self._image_path = image_path
        self._width = width
        self._height = height
        self._frame: UInt8Image | None = None

    def open(self) -> None:
        if self._image_path is None:
            self._frame = create_synthetic_frame(self._width, self._height)
            return
        frame = cv2.imread(str(self._image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise CameraError(f"Unable to read image: {self._image_path}")
        self._frame = np.asarray(frame, dtype=np.uint8)

    def read_frame(self) -> UInt8Image:
        if self._frame is None:
            raise CameraError("Image source is not open")
        return self._frame.copy()

    def close(self) -> None:
        self._frame = None


def create_synthetic_frame(width: int = 1280, height: int = 720) -> UInt8Image:
    frame = np.full((height, width, 3), (28, 31, 36), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    center = (width // 2, height // 2)
    axes = (max(width // 6, 20), max(height // 4, 20))
    cv2.ellipse(mask, center, axes, -8.0, 0.0, 360.0, 255, thickness=-1)
    cv2.circle(mask, (center[0] + axes[0] // 2, center[1] - axes[1] // 2), axes[1] // 3, 255, -1)
    frame[mask > 0] = (72, 205, 118)
    cv2.ellipse(frame, center, axes, -8.0, 205.0, 330.0, (105, 235, 155), thickness=5)
    return frame
