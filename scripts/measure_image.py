from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2

from size_estimator.config import AppConfig, load_config
from size_estimator.main import run_once, save_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment the main object in one image using a manually injected distance"
    )
    parser.add_argument("image", type=Path)
    distance = parser.add_mutually_exclusive_group(required=True)
    distance.add_argument("--distance-m", type=float, help="Injected distance in meters")
    distance.add_argument(
        "--distance-mm", type=float, help="Injected distance in millimeters (legacy/sensor units)"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", type=Path, default=Path("models/yolo-seg.pt"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument(
        "--refinement-model",
        type=Path,
        default=Path("models/yoloe-26s-seg-pf.pt"),
    )
    parser.add_argument("--refinement-confidence", type=float, default=0.05)
    parser.add_argument("--minimum-primary-containment", type=float, default=0.8)
    parser.add_argument("--fallback-model", type=Path, default=Path("models/sam2.1_t.pt"))
    parser.add_argument("--fallback-confidence", type=float, default=0.8)
    parser.add_argument("--no-box-refinement", action="store_true")
    parser.add_argument("--yolo-only", action="store_true")
    parser.add_argument("--device", default="0")
    parser.add_argument("--cell-size-mm", type=float)
    parser.add_argument("--output-directory", type=Path, default=Path("data/outputs/images"))
    parser.add_argument("--display", action="store_true")
    return parser


def build_image_config(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    distance_mm = args.distance_m * 1000.0 if args.distance_m is not None else args.distance_mm
    runtime = config.runtime.model_copy(
        update={
            "mode": "mock",
            "display": args.display,
            "save_annotated_frame": True,
            "save_json": True,
            "output_directory": args.output_directory,
        }
    )
    camera = config.camera.model_copy(update={"source_path": args.image})
    segmentation = config.segmentation.model_copy(
        update={
            "backend": "yolo" if args.yolo_only else "hybrid",
            "model_path": args.model,
            "confidence_threshold": args.confidence,
            "device": args.device,
            "refinement_model_path": args.refinement_model,
            "refinement_confidence_threshold": args.refinement_confidence,
            "minimum_primary_containment": args.minimum_primary_containment,
            "fallback_model_path": args.fallback_model,
            "fallback_confidence_threshold": args.fallback_confidence,
            "box_refinement_enabled": not args.no_box_refinement,
        }
    )
    calibration = config.calibration
    if args.calibration is not None:
        calibration = calibration.model_copy(update={"file_path": args.calibration})
    quadtree = config.quadtree.model_copy(update={"mode": "grid"})
    if args.cell_size_mm is not None:
        quadtree = quadtree.model_copy(update={"target_cell_size_mm": args.cell_size_mm})
    return config.model_copy(
        update={
            "runtime": runtime,
            "camera": camera,
            "calibration": calibration,
            "segmentation": segmentation,
            "mock": config.mock.model_copy(update={"distance_mm": distance_mm}),
            "quadtree": quadtree,
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if not args.model.is_file():
        parser.error(f"Segmentation model not found: {args.model}")
    if not args.yolo_only and not args.fallback_model.is_file():
        parser.error(f"SAM2 fallback model not found: {args.fallback_model}")
    if not args.yolo_only and not args.refinement_model.is_file():
        parser.error(f"YOLOE refinement model not found: {args.refinement_model}")
    injected_distance = args.distance_m if args.distance_m is not None else args.distance_mm
    if injected_distance <= 0.0:
        parser.error("The injected distance must be positive")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between zero and one")
    if not 0.0 <= args.fallback_confidence <= 1.0:
        parser.error("--fallback-confidence must be between zero and one")
    if not 0.0 <= args.refinement_confidence <= 1.0:
        parser.error("--refinement-confidence must be between zero and one")
    if not 0.0 <= args.minimum_primary_containment <= 1.0:
        parser.error("--minimum-primary-containment must be between zero and one")
    if args.cell_size_mm is not None and args.cell_size_mm <= 0.0:
        parser.error("--cell-size-mm must be positive")

    config = build_image_config(load_config(args.config), args)
    result = run_once(config)
    image_path, json_path = save_result(
        result,
        config.runtime.output_directory,
        save_annotated_frame=True,
        save_json=True,
    )
    measurement = result.measurement
    print(f"Valid: {measurement.is_valid}")
    print(f"Distance: {measurement.distance_mm / 1000.0:.3f} m")
    print(
        f"Estimated width x height: {measurement.estimated_width_mm:.2f} x "
        f"{measurement.estimated_height_mm:.2f} mm"
    )
    print(f"Visible area: {measurement.visible_area_mm2:.2f} mm^2")
    print(f"Grid cells: {len(measurement.accepted_quadtree_cells)}")
    print(f"Mask source: {result.segmentation.model_source}")
    print(f"Mask quality score: {result.segmentation.quality_score:.3f}")
    for warning in measurement.warnings:
        print(f"Warning: {warning}")
    print(f"Annotated image: {image_path}")
    print(f"Measurement JSON: {json_path}")

    if args.display:
        cv2.imshow("Main object distance grid", result.annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0 if result.measurement.is_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
