from __future__ import annotations

from datetime import UTC, datetime

from size_estimator.domain.models import DistanceReading


class MockDistanceSensor:
    def __init__(self, distance_mm: float) -> None:
        if distance_mm <= 0.0:
            raise ValueError("Mock distance must be positive")
        self._distance_mm = distance_mm
        self._is_open = False

    def open(self) -> None:
        self._is_open = True

    def read_distance_mm(self) -> DistanceReading:
        if not self._is_open:
            raise RuntimeError("Mock distance sensor is not open")
        return DistanceReading(timestamp=datetime.now(UTC), distance_mm=self._distance_mm)

    def close(self) -> None:
        self._is_open = False
