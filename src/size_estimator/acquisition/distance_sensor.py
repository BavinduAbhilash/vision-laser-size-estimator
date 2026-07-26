from __future__ import annotations

from collections import deque
from statistics import median


class MedianDistanceFilter:
    def __init__(self, window_size: int) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self._samples: deque[float] = deque(maxlen=window_size)

    def add(self, value: float) -> float:
        self._samples.append(value)
        return float(median(self._samples))

    def clear(self) -> None:
        self._samples.clear()

    @property
    def sample_count(self) -> int:
        return len(self._samples)
