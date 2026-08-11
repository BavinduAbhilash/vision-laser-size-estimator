from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import serial

from size_estimator.acquisition.camera import CameraError
from size_estimator.acquisition.serial_distance_sensor import SerialDistanceSensor
from size_estimator.calibration.calibration_loader import load_calibration
from size_estimator.config import AppConfig
from size_estimator.domain.interfaces import ObjectSegmenter
from size_estimator.domain.models import UInt8Image
from size_estimator.pipeline.measurement_pipeline import MeasurementPipeline
from size_estimator.simulation.laser_server import LaserSerialSimulator
from size_estimator.simulation.models import (
    HardwareSimulationReport,
    SimulationFrameRecord,
)
from size_estimator.simulation.simulated_camera import SimulatedCameraSource
from size_estimator.simulation.world import SimulationWorld
from size_estimator.vision.mock_segmenter import MockSegmenter
from size_estimator.vision.yolo_segmenter import YoloSegmenter

LOGGER = logging.getLogger(__name__)


def _create_segmenter(config: AppConfig) -> ObjectSegmenter:
    if config.segmentation.backend == "mock":
        return MockSegmenter()
    return YoloSegmenter(
        config.segmentation.model_path,
        config.segmentation.confidence_threshold,
        config.segmentation.device,
    )


def run_hardware_simulation(
    config: AppConfig,
) -> tuple[HardwareSimulationReport, Path | None]:
    if config.runtime.mode != "simulation":
        raise ValueError("Hardware simulation runner requires runtime.mode: simulation")

    intrinsics = load_calibration(config.calibration.file_path)
    simulation = config.simulation
    world = SimulationWorld(simulation.distance)
    camera = SimulatedCameraSource(world, intrinsics, simulation.camera, simulation.seed)
    laser_server = LaserSerialSimulator(world, simulation.laser, simulation.seed)
    started_at = datetime.now(UTC)
    records: list[SimulationFrameRecord] = []

    laser_server.start()
    sensor = SerialDistanceSensor(
        port=laser_server.serial_url,
        baud_rate=config.serial.baud_rate,
        timeout_seconds=config.serial.timeout_seconds,
        min_distance_mm=config.serial.min_distance_mm,
        max_distance_mm=config.serial.max_distance_mm,
        median_window=config.serial.median_window,
        stale_after_seconds=config.serial.stale_after_seconds,
    )
    pipeline = MeasurementPipeline(
        camera=camera,
        distance_sensor=sensor,
        segmenter=_create_segmenter(config),
        intrinsics=intrinsics,
        serial_config=config.serial,
        mask_config=config.mask,
        quadtree_config=config.quadtree,
    )

    pipeline_open = False
    observed_forced_disconnects = 0
    try:
        pipeline.open()
        pipeline_open = True
        for frame_index in range(simulation.frame_count):
            observed_forced_disconnects = _reconnect_after_forced_disconnect(
                sensor,
                laser_server,
                observed_forced_disconnects,
            )
            frame_started = time.monotonic()
            try:
                result = pipeline.process_frame()
            except CameraError as error:
                records.append(
                    SimulationFrameRecord(
                        frame_index=frame_index,
                        timestamp=datetime.now(UTC),
                        expected_distance_mm=camera.last_distance_mm,
                        measured_distance_mm=None,
                        measurement_valid=False,
                        width_mm=None,
                        height_mm=None,
                        area_mm2=None,
                        annotated_frame_path=None,
                        warnings=(),
                        error=str(error),
                    )
                )
            except serial.SerialException as error:
                records.append(
                    SimulationFrameRecord(
                        frame_index=frame_index,
                        timestamp=datetime.now(UTC),
                        expected_distance_mm=camera.last_distance_mm,
                        measured_distance_mm=None,
                        measurement_valid=False,
                        width_mm=None,
                        height_mm=None,
                        area_mm2=None,
                        annotated_frame_path=None,
                        warnings=(),
                        error=f"Serial transport failure: {error}",
                    )
                )
                sensor.close()
                sensor.open()
            else:
                output_path = _save_simulation_frame(config, result.annotated_frame, frame_index)
                measurement = result.measurement
                records.append(
                    SimulationFrameRecord(
                        frame_index=frame_index,
                        timestamp=measurement.timestamp,
                        expected_distance_mm=camera.last_distance_mm,
                        measured_distance_mm=measurement.distance_mm,
                        measurement_valid=measurement.is_valid,
                        width_mm=measurement.estimated_width_mm,
                        height_mm=measurement.estimated_height_mm,
                        area_mm2=measurement.visible_area_mm2,
                        annotated_frame_path=output_path,
                        warnings=measurement.warnings,
                    )
                )

            observed_forced_disconnects = _reconnect_after_forced_disconnect(
                sensor,
                laser_server,
                observed_forced_disconnects,
            )
            elapsed = time.monotonic() - frame_started
            remaining = simulation.frame_interval_seconds - elapsed
            if remaining > 0.0:
                time.sleep(remaining)
    finally:
        if pipeline_open:
            pipeline.close()
        laser_server.stop()

    report = HardwareSimulationReport(
        started_at=started_at,
        ended_at=datetime.now(UTC),
        seed=simulation.seed,
        requested_frames=simulation.frame_count,
        expected_object_width_mm=simulation.camera.object_width_mm,
        expected_object_height_mm=simulation.camera.object_height_mm,
        minimum_valid_fraction=simulation.acceptance.minimum_valid_fraction,
        max_mean_absolute_distance_error_mm=(
            simulation.acceptance.max_mean_absolute_distance_error_mm
        ),
        max_mean_dimension_relative_error=(simulation.acceptance.max_mean_dimension_relative_error),
        records=tuple(records),
        laser_stats=laser_server.stats(),
    )
    report_path = _save_report(config, report)
    return report, report_path


def _reconnect_after_forced_disconnect(
    sensor: SerialDistanceSensor,
    laser_server: LaserSerialSimulator,
    observed_disconnects: int,
) -> int:
    forced_disconnects = laser_server.stats().forced_disconnects
    if forced_disconnects <= observed_disconnects:
        return observed_disconnects
    sensor.close()
    sensor.open()
    return forced_disconnects


def _save_simulation_frame(
    config: AppConfig,
    frame: UInt8Image,
    frame_index: int,
) -> Path | None:
    interval = config.simulation.save_every_n_frames
    should_save = (
        config.runtime.save_annotated_frame
        and interval > 0
        and (frame_index % interval == 0 or frame_index == config.simulation.frame_count - 1)
    )
    if not should_save:
        return None
    output_directory = config.runtime.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / f"hardware_simulation_{frame_index:04d}.png"
    if not cv2.imwrite(str(output_path), frame):
        raise OSError(f"Unable to save simulation frame: {output_path}")
    return output_path


def _save_report(config: AppConfig, report: HardwareSimulationReport) -> Path | None:
    if not config.runtime.save_json:
        return None
    output_directory = config.runtime.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    stamp = report.started_at.strftime("%Y%m%dT%H%M%S_%fZ")
    report_path = output_directory / f"hardware_simulation_{stamp}.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    LOGGER.info("Hardware simulation report written to %s", report_path)
    return report_path
