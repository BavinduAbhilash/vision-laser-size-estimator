from __future__ import annotations

import math
import re
import time
from datetime import UTC, datetime

import serial

from size_estimator.acquisition.distance_sensor import MedianDistanceFilter
from size_estimator.domain.models import DistanceReading

DISTANCE_LINE = re.compile(r"^DIST_MM:([+-]?(?:\d+(?:\.\d*)?|\.\d+))$")


def parse_distance_line(line: str) -> float | None:
    match = DISTANCE_LINE.fullmatch(line.strip())
    if match is None:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) else None


class SerialDistanceSensor:
    def __init__(
        self,
        port: str | None,
        baud_rate: int,
        timeout_seconds: float,
        min_distance_mm: float,
        max_distance_mm: float,
        median_window: int,
        stale_after_seconds: float,
    ) -> None:
        self._port = port
        self._baud_rate = baud_rate
        self._timeout_seconds = timeout_seconds
        self._min_distance_mm = min_distance_mm
        self._max_distance_mm = max_distance_mm
        self._stale_after_seconds = stale_after_seconds
        self._filter = MedianDistanceFilter(median_window)
        self._serial: serial.SerialBase | None = None
        self._last_valid: DistanceReading | None = None

    def open(self) -> None:
        if not self._port:
            raise ValueError("A serial port must be configured for hardware mode")
        self._filter.clear()
        self._last_valid = None
        self._serial = serial.serial_for_url(
            self._port,
            baudrate=self._baud_rate,
            timeout=min(self._timeout_seconds, 0.25),
        )

    def read_distance_mm(self) -> DistanceReading:
        if self._serial is None:
            raise RuntimeError("Serial distance sensor is not open")

        deadline = time.monotonic() + self._timeout_seconds
        while time.monotonic() < deadline:
            raw_line = self._serial.readline().decode("ascii", errors="replace")
            value = parse_distance_line(raw_line)
            if value is None:
                continue
            if not self._min_distance_mm <= value <= self._max_distance_mm:
                continue
            filtered = self._filter.add(value)
            reading = DistanceReading(timestamp=datetime.now(UTC), distance_mm=filtered)
            self._last_valid = reading
            return reading

        now = datetime.now(UTC)
        if self._last_valid is None:
            return DistanceReading(
                timestamp=now,
                distance_mm=float("nan"),
                is_stale=True,
                is_valid=False,
                warnings=("Timed out before receiving a valid distance reading.",),
            )

        age_seconds = (now - self._last_valid.timestamp).total_seconds()
        is_stale = age_seconds > self._stale_after_seconds
        warning = (
            "Last distance reading is stale."
            if is_stale
            else "No new serial reading; using the recent filtered value."
        )
        return DistanceReading(
            timestamp=self._last_valid.timestamp,
            distance_mm=self._last_valid.distance_mm,
            is_stale=is_stale,
            is_valid=not is_stale,
            warnings=(warning,),
        )

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None
