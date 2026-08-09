from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from size_estimator.training.dataset import (
    DatasetSummary,
    DatasetValidationError,
    validate_yolo_segmentation_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a distance-balanced dataset and train a YOLO segmentation model"
    )
    parser.add_argument("--data", type=Path, default=Path("configs/segmentation-dataset.yaml"))
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--base-model", type=Path, default=Path("models/base-seg.pt"))
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an interrupted Ultralytics checkpoint with optimizer and scheduler state",
    )
    parser.add_argument("--output", type=Path, default=Path("models/yolo-seg.pt"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument(
        "--optimizer",
        choices=("auto", "Adam", "AdamW", "MuSGD", "NAdam", "RAdam", "RMSProp", "SGD"),
        default="auto",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Initial learning rate (lr0); set explicitly when fine-tuning a completed model",
    )
    parser.add_argument(
        "--final-learning-rate-factor",
        type=float,
        help="Final learning-rate multiplier (lrf)",
    )
    parser.add_argument("--warmup-epochs", type=float, help="Warmup duration in epochs")
    parser.add_argument(
        "--close-mosaic",
        type=int,
        help="Disable mosaic augmentation for this many final epochs",
    )
    parser.add_argument("--cosine-learning-rate", action="store_true")
    parser.add_argument("--project", type=Path, default=Path("runs/segment"))
    parser.add_argument("--name", default="measured-object")
    parser.add_argument(
        "--skip-distance-audit",
        action="store_true",
        help="Allow training without paired laser-distance metadata",
    )
    return parser


def _positive(parser: argparse.ArgumentParser, name: str, value: int) -> None:
    if value <= 0:
        parser.error(f"{name} must be positive")


def _nonnegative(parser: argparse.ArgumentParser, name: str, value: int) -> None:
    if value < 0:
        parser.error(f"{name} must be non-negative")


def _print_summary(summary: DatasetSummary) -> None:
    print(f"Dataset: {summary.root}")
    print(f"Classes: {', '.join(summary.class_names)}")
    for split in summary.splits:
        distance_text = "not audited"
        if split.minimum_distance_mm is not None and split.maximum_distance_mm is not None:
            distance_text = f"{split.minimum_distance_mm:.1f}..{split.maximum_distance_mm:.1f} mm"
        print(
            f"  {split.name}: {split.image_count} images, {split.instance_count} instances, "
            f"distance {distance_text}"
        )


def _write_resolved_dataset_config(source: Path, root: Path, destination: Path) -> Path:
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise DatasetValidationError("Dataset configuration root must be a mapping")
    raw["path"] = root.as_posix()
    destination.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _positive(parser, "--epochs", args.epochs)
    _positive(parser, "--image-size", args.image_size)
    _positive(parser, "--batch", args.batch)
    _nonnegative(parser, "--workers", args.workers)
    _nonnegative(parser, "--patience", args.patience)
    if args.learning_rate is not None and args.learning_rate <= 0.0:
        parser.error("--learning-rate must be positive")
    if args.final_learning_rate_factor is not None and args.final_learning_rate_factor <= 0.0:
        parser.error("--final-learning-rate-factor must be positive")
    if args.warmup_epochs is not None and args.warmup_epochs < 0.0:
        parser.error("--warmup-epochs must be non-negative")
    if args.close_mosaic is not None and args.close_mosaic < 0:
        parser.error("--close-mosaic must be non-negative")

    try:
        summary = validate_yolo_segmentation_dataset(
            args.data,
            args.metadata,
            require_distance_metadata=not args.skip_distance_audit,
        )
    except DatasetValidationError as error:
        parser.error(str(error))
    _print_summary(summary)

    resume_checkpoint = args.resume.resolve() if args.resume is not None else None
    if resume_checkpoint is not None and not resume_checkpoint.is_file():
        parser.error(f"Resume checkpoint not found: {resume_checkpoint}")
    base_model = args.base_model.resolve()
    if resume_checkpoint is None and not base_model.is_file():
        parser.error(
            f"Base segmentation checkpoint not found: {base_model}. "
            "Place pretrained segmentation weights there; downloads are intentionally disabled."
        )
    try:
        from ultralytics import YOLO
    except ImportError as error:
        parser.error(f"Install training dependencies with 'uv sync --extra yolo': {error}")

    model = YOLO(str(resume_checkpoint or base_model))
    test_metrics: dict[str, float] | None = None
    with tempfile.TemporaryDirectory(prefix="size-estimator-dataset-") as temporary_directory:
        resolved_data = _write_resolved_dataset_config(
            args.data.resolve(),
            summary.root,
            Path(temporary_directory) / "dataset.yaml",
        )
        train_options: dict[str, Any] = {
            "data": str(resolved_data),
            "epochs": args.epochs,
            "imgsz": args.image_size,
            "batch": args.batch,
            "device": args.device,
            "workers": args.workers,
            "patience": args.patience,
            "project": str(args.project.resolve()),
            "name": args.name,
            "plots": True,
            "resume": resume_checkpoint is not None,
            "optimizer": args.optimizer,
            "cos_lr": args.cosine_learning_rate,
        }
        if args.learning_rate is not None:
            train_options["lr0"] = args.learning_rate
        if args.final_learning_rate_factor is not None:
            train_options["lrf"] = args.final_learning_rate_factor
        if args.warmup_epochs is not None:
            train_options["warmup_epochs"] = args.warmup_epochs
        if args.close_mosaic is not None:
            train_options["close_mosaic"] = args.close_mosaic
        result: Any = model.train(**train_options)
        save_dir = Path(result.save_dir)
        best_weights = save_dir / "weights" / "best.pt"
        if not best_weights.is_file():
            raise RuntimeError(
                f"Training completed but best weights were not found: {best_weights}"
            )
        has_test_split = any(
            split.name == "test" and split.image_count > 0 for split in summary.splits
        )
        if has_test_split:
            test_result: Any = YOLO(str(best_weights)).val(
                data=str(resolved_data),
                split="test",
                imgsz=args.image_size,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                plots=True,
            )
            test_metrics = {
                str(name): float(value) for name, value in test_result.results_dict.items()
            }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, output)
    if test_metrics is not None:
        metrics_path = output.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        print(f"Held-out test metrics: {metrics_path}")
    print(f"Best checkpoint: {output}")
    print("Set segmentation.backend to 'yolo' and segmentation.model_path to this checkpoint.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
