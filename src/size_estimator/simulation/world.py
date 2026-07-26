from __future__ import annotations

import math
import time

from size_estimator.config import DistanceProfileConfig


class SimulationWorld:
    """Shared monotonic world state used by camera and laser simulators."""

    def __init__(self, profile: DistanceProfileConfig) -> None:
        self._profile = profile
        self._started_at = time.monotonic()

    def reset(self) -> None:
        self._started_at = time.monotonic()

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    def distance_mm(self, elapsed_seconds: float | None = None) -> float:
        elapsed = self.elapsed_seconds if elapsed_seconds is None else max(0.0, elapsed_seconds)
        profile = self._profile
        if profile.waveform == "static":
            value = profile.base_distance_mm
        elif profile.waveform == "sine":
            phase = 2.0 * math.pi * elapsed / profile.period_seconds
            value = profile.base_distance_mm + profile.amplitude_mm * math.sin(phase)
        else:
            phase = (elapsed / profile.period_seconds) % 1.0
            triangle = 1.0 - 4.0 * abs(phase - 0.5)
            value = profile.base_distance_mm + profile.amplitude_mm * triangle
        return min(max(value, profile.min_distance_mm), profile.max_distance_mm)
