from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import fsum
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class LaserSimulatorStats:
    client_connections: int
    active_clients: int
    generated_samples: int
    valid_samples: int
    malformed_samples: int
    dropped_samples: int
    outlier_samples: int
    forced_disconnects: int
    bytes_sent: int

    def to_dict(self) -> dict[str, int]:
        return {
            "client_connections": self.client_connections,
            "active_clients": self.active_clients,
            "generated_samples": self.generated_samples,
            "valid_samples": self.valid_samples,
            "malformed_samples": self.malformed_samples,
            "dropped_samples": self.dropped_samples,
            "outlier_samples": self.outlier_samples,
            "forced_disconnects": self.forced_disconnects,
            "bytes_sent": self.bytes_sent,
        }


@dataclass(frozen=True, slots=True)
class SimulationFrameRecord:
    frame_index: int
    timestamp: datetime
    expected_distance_mm: float
    measured_distance_mm: float | None
    measurement_valid: bool
    width_mm: float | None
    height_mm: float | None
    area_mm2: float | None
    annotated_frame_path: Path | None
    warnings: tuple[str, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp.isoformat(),
            "expected_distance_mm": self.expected_distance_mm,
            "measured_distance_mm": self.measured_distance_mm,
            "measurement_valid": self.measurement_valid,
            "width_mm": self.width_mm,
            "height_mm": self.height_mm,
            "area_mm2": self.area_mm2,
            "annotated_frame_path": (
                str(self.annotated_frame_path) if self.annotated_frame_path is not None else None
            ),
            "warnings": list(self.warnings),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class HardwareSimulationReport:
    started_at: datetime
    ended_at: datetime
    seed: int
    requested_frames: int
    expected_object_width_mm: float
    expected_object_height_mm: float
    minimum_valid_fraction: float
    max_mean_absolute_distance_error_mm: float
    max_mean_dimension_relative_error: float
    records: tuple[SimulationFrameRecord, ...]
    laser_stats: LaserSimulatorStats

    @property
    def completed_frames(self) -> int:
        return sum(record.error is None for record in self.records)

    @property
    def valid_measurements(self) -> int:
        return sum(record.measurement_valid for record in self.records)

    @property
    def camera_or_transport_failures(self) -> int:
        return sum(record.error is not None for record in self.records)

    @property
    def valid_fraction(self) -> float:
        return self.valid_measurements / self.requested_frames

    @property
    def mean_absolute_distance_error_mm(self) -> float:
        errors = [
            abs(record.measured_distance_mm - record.expected_distance_mm)
            for record in self.records
            if record.measurement_valid and record.measured_distance_mm is not None
        ]
        return fsum(errors) / len(errors) if errors else float("inf")

    @property
    def mean_dimension_relative_error(self) -> float:
        errors: list[float] = []
        for record in self.records:
            if not record.measurement_valid:
                continue
            if record.width_mm is not None:
                errors.append(
                    abs(record.width_mm - self.expected_object_width_mm)
                    / self.expected_object_width_mm
                )
            if record.height_mm is not None:
                errors.append(
                    abs(record.height_mm - self.expected_object_height_mm)
                    / self.expected_object_height_mm
                )
        return fsum(errors) / len(errors) if errors else float("inf")

    @property
    def acceptance_passed(self) -> bool:
        return (
            self.valid_fraction >= self.minimum_valid_fraction
            and self.mean_absolute_distance_error_mm <= self.max_mean_absolute_distance_error_mm
            and self.mean_dimension_relative_error <= self.max_mean_dimension_relative_error
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat(),
            "duration_seconds": (self.ended_at - self.started_at).total_seconds(),
            "seed": self.seed,
            "requested_frames": self.requested_frames,
            "expected_object_width_mm": self.expected_object_width_mm,
            "expected_object_height_mm": self.expected_object_height_mm,
            "completed_frames": self.completed_frames,
            "valid_measurements": self.valid_measurements,
            "valid_fraction": self.valid_fraction,
            "camera_or_transport_failures": self.camera_or_transport_failures,
            "mean_absolute_distance_error_mm": self.mean_absolute_distance_error_mm,
            "mean_dimension_relative_error": self.mean_dimension_relative_error,
            "acceptance": {
                "passed": self.acceptance_passed,
                "minimum_valid_fraction": self.minimum_valid_fraction,
                "max_mean_absolute_distance_error_mm": (self.max_mean_absolute_distance_error_mm),
                "max_mean_dimension_relative_error": (self.max_mean_dimension_relative_error),
            },
            "laser_stats": self.laser_stats.to_dict(),
            "records": [record.to_dict() for record in self.records],
        }
