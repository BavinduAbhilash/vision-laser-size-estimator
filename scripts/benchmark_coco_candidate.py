from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from size_estimator.training.benchmark import (
    _prediction_arrays,
    _resize_bool_mask,
    binary_iou,
    largest_label_mask,
)
from size_estimator.training.dataset import IMAGE_SUFFIXES
from size_estimator.vision.hybrid_segmenter import HybridSegmenter
from size_estimator.vision.mask_selection import (
    SelectionPolicy,
    mask_containment_and_expansion,
    select_mask,
)
from size_estimator.vision.yolo_segmenter import YoloSegmenter

BoolArray = NDArray[np.bool_]
UInt8Image = NDArray[np.uint8]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a COCO-pretrained YOLO26 segmentation model as an additional "
            "everyday-object proposal source"
        )
    )
    parser.add_argument("--model", type=Path, default=Path("yolo26m-seg.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("data/openimages-generic"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.025)
    parser.add_argument(
        "--selection-policy",
        choices=("largest", "confidence", "balanced", "salient"),
        default="largest",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--baseline-report",
        type=Path,
        help="Matching deployed-proposal feature report used to quantify complementarity",
    )
    parser.add_argument("--agreement-primary-model", type=Path)
    parser.add_argument("--agreement-refinement-model", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/outputs/coco-candidate.benchmark.json"),
    )
    return parser


def _summary(values: Sequence[float]) -> dict[str, float]:
    scores = np.asarray(values, dtype=np.float64)
    if not scores.size:
        raise ValueError("Cannot summarize an empty score sequence")
    return {
        "mean_iou": float(scores.mean()),
        "median_iou": float(np.median(scores)),
        "iou50_rate": float(np.mean(scores >= 0.5)),
        "iou75_rate": float(np.mean(scores >= 0.75)),
    }


def _candidate_features(mask: BoolArray, confidence: float) -> dict[str, float]:
    height, width = mask.shape
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return {
            "area_fraction": 0.0,
            "center_x": 0.5,
            "center_y": 0.5,
            "center_distance": 1.0,
            "bbox_area_fraction": 0.0,
            "bbox_fill_fraction": 0.0,
            "edge_coverage": 0.0,
            "foreground_probability": 0.0,
            "background_probability": 1.0,
            "uncertain_fraction": 0.0,
        }
    center_x = float(columns.mean() / max(1, width - 1))
    center_y = float(rows.mean() / max(1, height - 1))
    bbox_pixels = int((columns.max() - columns.min() + 1) * (rows.max() - rows.min() + 1))
    edge_coverage = float(
        (mask[0, :].mean() + mask[-1, :].mean() + mask[:, 0].mean() + mask[:, -1].mean()) / 4.0
    )
    return {
        "area_fraction": float(rows.size / mask.size),
        "center_x": center_x,
        "center_y": center_y,
        "center_distance": min(
            1.0,
            float(np.hypot(center_x - 0.5, center_y - 0.5) / np.sqrt(0.5)),
        ),
        "bbox_area_fraction": float(bbox_pixels / mask.size),
        "bbox_fill_fraction": float(rows.size / bbox_pixels),
        "edge_coverage": edge_coverage,
        "foreground_probability": confidence,
        "background_probability": 1.0 - confidence,
        "uncertain_fraction": 0.0,
    }


def _agreement_features(current_mask: BoolArray, candidate_mask: BoolArray) -> dict[str, float]:
    if not np.any(current_mask) or not np.any(candidate_mask):
        return {
            "current_candidate_iou": 0.0,
            "current_contained_by_candidate": 0.0,
            "candidate_contained_by_current": 0.0,
            "candidate_current_area_ratio": 0.0,
        }
    current_containment, area_ratio = mask_containment_and_expansion(
        current_mask,
        candidate_mask,
    )
    candidate_containment, _ = mask_containment_and_expansion(
        candidate_mask,
        current_mask,
    )
    return {
        "current_candidate_iou": binary_iou(current_mask, candidate_mask),
        "current_contained_by_candidate": current_containment,
        "candidate_contained_by_current": candidate_containment,
        "candidate_current_area_ratio": area_ratio,
    }


def _load_baseline_rows(
    report_path: Path | None,
    *,
    split: str,
    sample_size: int,
    seed: int,
    image_names: Sequence[str],
) -> dict[str, dict[str, Any]] | None:
    if report_path is None:
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {"split": split, "sample_size": sample_size, "selection_seed": seed}
    mismatches = [
        f"{key}={report.get(key)!r} (expected {value!r})"
        for key, value in expected.items()
        if report.get(key) != value
    ]
    rows = cast(list[dict[str, Any]], report.get("images", []))
    mapped = {str(row.get("image")): row for row in rows}
    if len(mapped) != sample_size:
        mismatches.append(f"images={len(mapped)!r} (expected {sample_size!r})")
    if sorted(mapped) != sorted(image_names):
        mismatches.append("sampled image names do not match")
    if mismatches:
        raise ValueError("Baseline report mismatch: " + "; ".join(mismatches))
    return mapped


def _build_agreement_segmenter(args: argparse.Namespace) -> HybridSegmenter | None:
    paths = (args.agreement_primary_model, args.agreement_refinement_model)
    if paths == (None, None):
        return None
    if paths[0] is None or paths[1] is None:
        raise ValueError("Both agreement model paths must be provided together")
    segmenter = HybridSegmenter(
        YoloSegmenter(
            model_path=paths[0],
            confidence_threshold=0.15,
            device=args.device,
            image_size=640,
            selection_policy="largest",
        ),
        YoloSegmenter(
            model_path=paths[1],
            confidence_threshold=0.05,
            device=args.device,
            image_size=640,
            selection_policy="salient",
            model_source="yoloe-open-vocabulary-refinement",
        ),
        minimum_primary_containment=0.8,
        minimum_expansion=1.15,
        maximum_expansion=20.0,
        always_compare_fallback=True,
        minimum_competing_confidence_advantage=0.5,
        maximum_competing_quality_deficit=0.1,
        maximum_competing_area_ratio=3.0,
        minimum_accepted_quality=0.0,
    )
    segmenter.load()
    return segmenter


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.sample_size < 100:
        raise ValueError("The COCO-candidate benchmark requires at least 100 images")
    if args.image_size <= 0:
        raise ValueError("Image size must be positive")
    if not 0.0 < args.confidence <= 1.0:
        raise ValueError("Confidence must be inside (0, 1]")
    if not args.model.is_file():
        raise FileNotFoundError(f"Candidate model not found: {args.model}")

    image_root = args.dataset / "images" / args.split
    label_root = args.dataset / "labels" / args.split
    images = sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < args.sample_size:
        raise ValueError(f"Requested {args.sample_size} images but found {len(images)}")
    chosen = sorted(random.Random(args.seed).sample(images, args.sample_size))
    image_names = [path.name for path in chosen]
    baseline_rows = _load_baseline_rows(
        args.baseline_report,
        split=args.split,
        sample_size=args.sample_size,
        seed=args.seed,
        image_names=image_names,
    )

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Install the YOLO dependencies before benchmarking") from error

    model = YOLO(str(args.model))
    agreement_segmenter = _build_agreement_segmenter(args)
    selection_policy = cast(SelectionPolicy, args.selection_policy)
    rows: list[dict[str, Any]] = []
    candidate_ious: list[float] = []
    started = time.perf_counter()
    for index, image_path in enumerate(chosen, start=1):
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read sampled image: {image_path}")
        height, width = frame.shape[:2]
        label_path = (label_root / image_path.relative_to(image_root)).with_suffix(".txt")
        target = largest_label_mask(label_path, (height, width))
        prediction_batch: Any = model.predict(
            source=frame,
            imgsz=args.image_size,
            conf=args.confidence,
            device=args.device,
            verbose=False,
            max_det=100,
            retina_masks=True,
            end2end=False,
        )
        result = prediction_batch[0]
        masks, confidences = _prediction_arrays(result)
        selected = select_mask(masks, confidences, args.confidence, selection_policy)
        if selected is None:
            candidate_mask = np.zeros((height, width), dtype=bool)
            candidate_confidence = 0.0
            candidate_quality = 0.0
            class_id: int | None = None
            class_name: str | None = None
        else:
            candidate_mask = _resize_bool_mask(selected.mask, width, height)
            candidate_confidence = selected.confidence
            candidate_quality = selected.quality_score
            class_id = int(result.boxes.cls[selected.index].item())
            names = result.names
            class_name = (
                str(names.get(class_id, class_id)) if isinstance(names, dict) else str(class_id)
            )
        candidate_iou = binary_iou(candidate_mask, target)
        candidate_ious.append(candidate_iou)
        features = _candidate_features(candidate_mask, candidate_confidence)
        current_iou: float | None = None
        current_source: str | None = None
        if agreement_segmenter is not None:
            current = agreement_segmenter.segment(cast(UInt8Image, frame))
            current_mask = current.mask > 0
            current_iou = binary_iou(current_mask, target)
            current_source = current.model_source
            features.update(_agreement_features(current_mask, candidate_mask))
        else:
            features.update(
                {
                    "current_candidate_iou": 0.0,
                    "current_contained_by_candidate": 0.0,
                    "candidate_contained_by_current": 0.0,
                    "candidate_current_area_ratio": 0.0,
                }
            )
        row: dict[str, Any] = {
            "image": image_path.name,
            "candidate_iou": candidate_iou,
            "candidate_confidence": candidate_confidence,
            "candidate_quality": candidate_quality,
            "candidate_class_id": class_id,
            "candidate_class_name": class_name,
            "probability_mean": candidate_confidence,
            "probability_max": candidate_confidence,
            "candidate_features": features,
            "agreement_current_iou": current_iou,
            "agreement_current_source": current_source,
        }
        if baseline_rows is not None:
            row["current_deployed_iou"] = float(baseline_rows[image_path.name]["proposal_iou"])
        rows.append(row)
        if index % 10 == 0 or index == len(chosen):
            print(f"Evaluated {index}/{len(chosen)} images", flush=True)

    baseline_summary: dict[str, Any] | None = None
    if baseline_rows is not None:
        baseline_ious = [float(baseline_rows[row["image"]]["proposal_iou"]) for row in rows]
        oracle_ious = [
            max(current_iou, candidate_iou)
            for current_iou, candidate_iou in zip(
                baseline_ious,
                candidate_ious,
                strict=True,
            )
        ]
        baseline_summary = {
            "report": str(args.baseline_report.resolve()),
            "current": _summary(baseline_ious),
            "candidate": _summary(candidate_ious),
            "current_plus_candidate_oracle": _summary(oracle_ious),
            "candidate_wins": sum(
                candidate_iou > current_iou
                for current_iou, candidate_iou in zip(
                    baseline_ious,
                    candidate_ious,
                    strict=True,
                )
            ),
        }
    agreement_ious = [
        float(row["agreement_current_iou"])
        for row in rows
        if row["agreement_current_iou"] is not None
    ]
    return {
        "model": str(args.model.resolve()),
        "dataset": str(args.dataset.resolve()),
        "split": args.split,
        "sample_size": args.sample_size,
        "selection_seed": args.seed,
        "image_size": args.image_size,
        "confidence": args.confidence,
        "selection_policy": selection_policy,
        "inference_head": "one-to-many",
        "elapsed_seconds": time.perf_counter() - started,
        "baseline": baseline_summary,
        "agreement_current": _summary(agreement_ious) if agreement_ious else None,
        "candidate": _summary(candidate_ious),
        "images": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Candidate: {report['candidate']}")
    if report["baseline"] is not None:
        print(f"Current pipeline and candidate oracle: {report['baseline']}")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
