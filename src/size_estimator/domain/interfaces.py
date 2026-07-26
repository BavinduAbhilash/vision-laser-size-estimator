from __future__ import annotations

from typing import Protocol

from size_estimator.domain.models import DistanceReading, SegmentationResult, UInt8Image


class CameraSource(Protocol):
    def open(self) -> None: ...

    def read_frame(self) -> UInt8Image: ...

    def close(self) -> None: ...


class DistanceSensor(Protocol):
    def open(self) -> None: ...

    def read_distance_mm(self) -> DistanceReading: ...

    def close(self) -> None: ...


class ObjectSegmenter(Protocol):
    def load(self) -> None: ...

    def segment(self, frame: UInt8Image) -> SegmentationResult: ...
