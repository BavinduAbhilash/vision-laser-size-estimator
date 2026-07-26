from __future__ import annotations

import time

import pytest

from size_estimator.acquisition.serial_distance_sensor import SerialDistanceSensor
from size_estimator.config import (
    DistanceProfileConfig,
    SimulatedLaserConfig,
)
from size_estimator.simulation.laser_server import LaserSerialSimulator
from size_estimator.simulation.world import SimulationWorld


def test_tcp_laser_simulator_exercises_real_serial_adapter() -> None:
    world = SimulationWorld(DistanceProfileConfig(base_distance_mm=625.0))
    laser_config = SimulatedLaserConfig(
        port=0,
        sample_rate_hz=120.0,
        gaussian_noise_std_mm=0.0,
        malformed_every_n_samples=3,
        dropout_every_n_samples=4,
        outlier_every_n_samples=5,
        outlier_amount_mm=300.0,
    )
    server = LaserSerialSimulator(world, laser_config, seed=12)
    server.start()
    sensor = SerialDistanceSensor(
        port=server.serial_url,
        baud_rate=115200,
        timeout_seconds=0.3,
        min_distance_mm=100.0,
        max_distance_mm=2000.0,
        median_window=5,
        stale_after_seconds=1.0,
    )
    sensor.open()
    try:
        readings = [sensor.read_distance_mm() for _ in range(6)]
        deadline = time.monotonic() + 1.0
        while server.stats().generated_samples < 12 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        sensor.close()
        server.stop()

    assert all(reading.is_valid for reading in readings)
    assert readings[-1].distance_mm == pytest.approx(625.0)
    stats = server.stats()
    assert stats.client_connections == 1
    assert stats.active_clients == 0
    assert stats.malformed_samples > 0
    assert stats.dropped_samples > 0
    assert stats.outlier_samples > 0
