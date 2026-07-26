from __future__ import annotations

from pathlib import Path

import pytest

from size_estimator.config import AppConfig, load_config
from size_estimator.simulation.runner import run_hardware_simulation


def simulation_config(tmp_path: Path, fault_injection: bool) -> AppConfig:
    config = load_config(Path("configs/hardware-simulation.yaml"))
    laser_updates: dict[str, object] = {
        "port": 0,
        "sample_rate_hz": 180.0,
        "gaussian_noise_std_mm": 0.0,
    }
    camera_updates: dict[str, object] = {
        "gaussian_noise_std": 0.0,
        "exposure_jitter_fraction": 0.0,
        "blur_kernel_size": 1,
        "motion_fraction": 0.0,
    }
    if fault_injection:
        laser_updates.update(
            {
                "malformed_every_n_samples": 3,
                "dropout_every_n_samples": 5,
                "outlier_every_n_samples": 4,
            }
        )
        camera_updates["dropout_every_n_frames"] = 4
    simulation = config.simulation.model_copy(
        update={
            "frame_count": 8 if fault_injection else 4,
            "frame_interval_seconds": 0.03,
            "save_every_n_frames": 2,
            "laser": config.simulation.laser.model_copy(update=laser_updates),
            "camera": config.simulation.camera.model_copy(update=camera_updates),
        }
    )
    return config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={"output_directory": tmp_path, "mode": "simulation"}
            ),
            "simulation": simulation,
        }
    )


def test_nominal_hardware_simulation_session(tmp_path: Path) -> None:
    config = simulation_config(tmp_path, fault_injection=False)
    report, report_path = run_hardware_simulation(config)

    assert report.requested_frames == 4
    assert report.completed_frames == 4
    assert report.valid_measurements == 4
    assert report.camera_or_transport_failures == 0
    assert report.acceptance_passed
    assert report.mean_absolute_distance_error_mm < 1.0
    assert report.mean_dimension_relative_error < 0.08
    assert report.laser_stats.client_connections == 1
    assert report_path is not None and report_path.is_file()
    widths = [record.width_mm for record in report.records]
    assert all(width is not None for width in widths)
    assert widths[0] == pytest.approx(220.0, rel=0.08)
    assert len(list(tmp_path.glob("hardware_simulation_*.png"))) == 3


def test_fault_injection_is_observable_and_session_continues(tmp_path: Path) -> None:
    config = simulation_config(tmp_path, fault_injection=True)
    report, _ = run_hardware_simulation(config)

    assert report.requested_frames == 8
    assert report.camera_or_transport_failures == 2
    assert report.valid_measurements >= 5
    assert report.laser_stats.malformed_samples > 0
    assert report.laser_stats.dropped_samples > 0
    assert report.laser_stats.outlier_samples > 0


def test_forced_laser_disconnect_reconnects_and_session_continues(tmp_path: Path) -> None:
    config = simulation_config(tmp_path, fault_injection=False)
    simulation = config.simulation.model_copy(
        update={
            "frame_count": 6,
            "laser": config.simulation.laser.model_copy(
                update={"sample_rate_hz": 100.0, "disconnect_after_samples": 1}
            ),
        }
    )
    config = config.model_copy(update={"simulation": simulation})

    report, _ = run_hardware_simulation(config)

    assert len(report.records) == 6
    assert report.valid_measurements >= 2
    assert report.laser_stats.forced_disconnects >= 2
    assert report.laser_stats.client_connections >= 2
