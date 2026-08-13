from __future__ import annotations

import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import cv2

from size_estimator.acquisition.camera import ImageCameraSource, OpenCVCameraSource
from size_estimator.acquisition.mock_distance_sensor import MockDistanceSensor
from size_estimator.acquisition.serial_distance_sensor import SerialDistanceSensor
from size_estimator.calibration.calibration_loader import load_calibration
from size_estimator.config import AppConfig, load_config
from size_estimator.domain.interfaces import CameraSource, DistanceSensor, ObjectSegmenter
from size_estimator.domain.models import CameraIntrinsics, PipelineFrameResult
from size_estimator.pipeline.measurement_pipeline import MeasurementPipeline
from size_estimator.simulation.simulated_camera import SimulatedCameraSource
from size_estimator.simulation.world import SimulationWorld
from size_estimator.vision.candidate_selector import LinearCandidateSelector
from size_estimator.vision.hybrid_segmenter import HybridSegmenter
from size_estimator.vision.mock_segmenter import MockSegmenter
from size_estimator.vision.sam2_segmenter import Sam2Segmenter
from size_estimator.vision.yolo_segmenter import YoloSegmenter

LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def create_camera(
    config: AppConfig,
    intrinsics: CameraIntrinsics | None = None,
) -> CameraSource:
    source_path = config.camera.source_path
    if config.runtime.mode == "simulation":
        resolved_intrinsics = intrinsics or load_calibration(config.calibration.file_path)
        return SimulatedCameraSource(
            SimulationWorld(config.simulation.distance),
            resolved_intrinsics,
            config.simulation.camera,
            config.simulation.seed,
        )
    if config.runtime.mode == "mock" and source_path is None:
        return ImageCameraSource(None, config.camera.width, config.camera.height)
    if source_path is not None and source_path.suffix.lower() in IMAGE_SUFFIXES:
        return ImageCameraSource(source_path, config.camera.width, config.camera.height)
    source: int | str = str(source_path) if source_path is not None else config.camera.index
    return OpenCVCameraSource(source, config.camera.width, config.camera.height)


def create_distance_sensor(config: AppConfig) -> DistanceSensor:
    if config.runtime.mode == "mock":
        return MockDistanceSensor(config.mock.distance_mm)
    return SerialDistanceSensor(
        port=config.serial.port,
        baud_rate=config.serial.baud_rate,
        timeout_seconds=config.serial.timeout_seconds,
        min_distance_mm=config.serial.min_distance_mm,
        max_distance_mm=config.serial.max_distance_mm,
        median_window=config.serial.median_window,
        stale_after_seconds=config.serial.stale_after_seconds,
    )


def create_segmenter(config: AppConfig) -> ObjectSegmenter:
    if config.segmentation.backend == "mock":
        return MockSegmenter()
    primary = YoloSegmenter(
        model_path=config.segmentation.model_path,
        confidence_threshold=config.segmentation.confidence_threshold,
        device=config.segmentation.device,
        image_size=config.segmentation.image_size,
        selection_policy="largest",
    )
    if config.segmentation.backend == "yolo":
        return primary
    point_corrector = (
        Sam2Segmenter(
            model_path=config.segmentation.fallback_model_path,
            confidence_threshold=config.segmentation.fallback_confidence_threshold,
            device=config.segmentation.device,
            selection_policy="salient",
        )
        if config.segmentation.fallback_model_path.is_file()
        else None
    )
    everyday_candidate: ObjectSegmenter | None = None
    candidate_selector: LinearCandidateSelector | None = None
    if (
        config.segmentation.everyday_candidate_enabled
        and config.segmentation.everyday_model_path.is_file()
        and config.segmentation.everyday_selector_path.is_file()
    ):
        everyday_candidate = YoloSegmenter(
            model_path=config.segmentation.everyday_model_path,
            confidence_threshold=config.segmentation.everyday_confidence_threshold,
            device=config.segmentation.device,
            image_size=config.segmentation.everyday_image_size,
            selection_policy="largest",
            model_source="coco-yolo26m-everyday-object",
            end_to_end=False,
            retina_masks=True,
        )
        candidate_selector = LinearCandidateSelector(
            config.segmentation.everyday_selector_path
        )
    if config.segmentation.refinement_model_path.is_file():
        return HybridSegmenter(
            primary,
            YoloSegmenter(
                model_path=config.segmentation.refinement_model_path,
                confidence_threshold=config.segmentation.refinement_confidence_threshold,
                device=config.segmentation.device,
                image_size=config.segmentation.refinement_image_size,
                selection_policy="salient",
                model_source="yoloe-open-vocabulary-refinement",
            ),
            point_corrector=point_corrector,
            automatic_refiner=(
                point_corrector if config.segmentation.box_refinement_enabled else None
            ),
            everyday_candidate=everyday_candidate,
            candidate_selector=candidate_selector,
            minimum_primary_containment=config.segmentation.minimum_primary_containment,
            minimum_expansion=config.segmentation.minimum_fallback_expansion,
            maximum_expansion=config.segmentation.maximum_fallback_expansion,
            always_compare_fallback=config.segmentation.always_compare_fallback,
            minimum_competing_confidence_advantage=(
                config.segmentation.minimum_competing_confidence_advantage
            ),
            maximum_competing_quality_deficit=(
                config.segmentation.maximum_competing_quality_deficit
            ),
            maximum_competing_area_ratio=config.segmentation.maximum_competing_area_ratio,
            minimum_refinement_agreement=(config.segmentation.minimum_box_refinement_agreement),
            minimum_refinement_area_ratio=(config.segmentation.minimum_box_refinement_area_ratio),
            maximum_refinement_area_ratio=(config.segmentation.maximum_box_refinement_area_ratio),
            minimum_accepted_quality=0.0,
        )
    if point_corrector is not None:
        return HybridSegmenter(
            primary,
            point_corrector,
            automatic_refiner=(
                point_corrector if config.segmentation.box_refinement_enabled else None
            ),
            minimum_refinement_agreement=(config.segmentation.minimum_box_refinement_agreement),
            minimum_refinement_area_ratio=(config.segmentation.minimum_box_refinement_area_ratio),
            maximum_refinement_area_ratio=(config.segmentation.maximum_box_refinement_area_ratio),
            minimum_accepted_quality=0.0,
        )
    raise FileNotFoundError(
        "Hybrid segmentation requires a local refinement or fallback checkpoint."
    )


def run_once(config: AppConfig) -> PipelineFrameResult:
    intrinsics = load_calibration(config.calibration.file_path)
    pipeline = MeasurementPipeline(
        camera=create_camera(config, intrinsics),
        distance_sensor=create_distance_sensor(config),
        segmenter=create_segmenter(config),
        intrinsics=intrinsics,
        serial_config=config.serial,
        mask_config=config.mask,
        quadtree_config=config.quadtree,
    )
    pipeline.open()
    try:
        return pipeline.process_frame()
    finally:
        pipeline.close()


def save_result(
    result: PipelineFrameResult,
    output_directory: Path,
    save_annotated_frame: bool,
    save_json: bool,
) -> tuple[Path | None, Path | None]:
    output_directory.mkdir(parents=True, exist_ok=True)
    stamp = result.measurement.timestamp.strftime("%Y%m%dT%H%M%S_%fZ")
    image_path = output_directory / f"measurement_{stamp}.png" if save_annotated_frame else None
    json_path = output_directory / f"measurement_{stamp}.json" if save_json else None
    if image_path is not None and not cv2.imwrite(str(image_path), result.annotated_frame):
        raise OSError(f"Unable to write annotated frame: {image_path}")
    if json_path is not None:
        json_path.write_text(
            json.dumps(result.measurement.to_dict(), indent=2),
            encoding="utf-8",
        )
    return image_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Estimate planar object size from a frame")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--mode", choices=("mock", "simulation", "hardware"))
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    runtime_updates: dict[str, object] = {}
    if args.mode is not None:
        runtime_updates["mode"] = args.mode
    if args.display:
        runtime_updates["display"] = True
    if args.no_save:
        runtime_updates["save_annotated_frame"] = False
        runtime_updates["save_json"] = False
    if runtime_updates:
        config = config.model_copy(
            update={"runtime": config.runtime.model_copy(update=runtime_updates)}
        )

    LOGGER.info("Running one measurement in %s mode", config.runtime.mode)
    result = run_once(config)
    measurement = result.measurement
    print(f"Valid: {measurement.is_valid}")
    print(f"Distance: {measurement.distance_mm / 1000.0:.3f} m")
    print(f"Width: {measurement.estimated_width_mm:.2f} mm")
    print(f"Height: {measurement.estimated_height_mm:.2f} mm")
    print(f"Visible mask area: {measurement.visible_area_mm2:.2f} mm^2")
    print(f"Weighted quadtree area: {measurement.quadtree_area_mm2:.2f} mm^2")
    print(f"Adaptive cells: {len(measurement.accepted_quadtree_cells)}")
    for warning in measurement.warnings:
        print(f"Warning: {warning}")

    if config.runtime.save_annotated_frame or config.runtime.save_json:
        image_path, json_path = save_result(
            result,
            config.runtime.output_directory,
            save_annotated_frame=config.runtime.save_annotated_frame,
            save_json=config.runtime.save_json,
        )
        if image_path is not None:
            print(f"Annotated frame: {image_path}")
        if json_path is not None:
            print(f"JSON result: {json_path}")

    if config.runtime.display:
        cv2.imshow("Vision and laser size estimator", result.annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0 if measurement.is_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
