from __future__ import annotations

import pytest

from size_estimator.config import DistanceProfileConfig
from size_estimator.simulation.world import SimulationWorld


def test_static_distance_profile() -> None:
    world = SimulationWorld(DistanceProfileConfig(base_distance_mm=725.0))
    assert world.distance_mm(123.0) == 725.0


def test_sine_distance_profile() -> None:
    world = SimulationWorld(
        DistanceProfileConfig(
            waveform="sine",
            base_distance_mm=600.0,
            amplitude_mm=100.0,
            period_seconds=4.0,
        )
    )
    assert world.distance_mm(0.0) == pytest.approx(600.0)
    assert world.distance_mm(1.0) == pytest.approx(700.0)
    assert world.distance_mm(3.0) == pytest.approx(500.0)


def test_triangle_distance_profile() -> None:
    world = SimulationWorld(
        DistanceProfileConfig(
            waveform="triangle",
            base_distance_mm=600.0,
            amplitude_mm=100.0,
            period_seconds=4.0,
        )
    )
    assert world.distance_mm(0.0) == pytest.approx(500.0)
    assert world.distance_mm(2.0) == pytest.approx(700.0)
    assert world.distance_mm(4.0) == pytest.approx(500.0)


def test_distance_profile_clamps_to_configured_limits() -> None:
    world = SimulationWorld(
        DistanceProfileConfig(
            waveform="sine",
            base_distance_mm=500.0,
            amplitude_mm=500.0,
            period_seconds=4.0,
            min_distance_mm=300.0,
            max_distance_mm=700.0,
        )
    )
    assert world.distance_mm(1.0) == 700.0
    assert world.distance_mm(3.0) == 300.0
