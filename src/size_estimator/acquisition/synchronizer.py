from __future__ import annotations

from dataclasses import dataclass

from size_estimator.domain.interfaces import CameraSource, DistanceSensor
from size_estimator.domain.models import DistanceReading, UInt8Image


@dataclass(frozen=True, slots=True)
class SynchronizedSample:
    frame: UInt8Image
    distance: DistanceReading


class MeasurementSynchronizer:
    def __init__(self, camera: CameraSource, distance_sensor: DistanceSensor) -> None:
        self._camera = camera
        self._distance_sensor = distance_sensor

    def acquire(self) -> SynchronizedSample:
        frame = self._camera.read_frame()
        distance = self._distance_sensor.read_distance_mm()
        return SynchronizedSample(frame=frame, distance=distance)
