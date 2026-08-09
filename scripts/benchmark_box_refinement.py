from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from size_estimator.training.benchmark import (
    _prediction_arrays,
    _resize_bool_mask,
    binary_iou,
    largest_label_mask,
)
from size_estimator.training.dataset import IMAGE_SUFFIXES
from size_estimator.vision.mask_selection import (
    SelectedMask,
    mask_containment_and_expansion,
    select_mask,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate SAM2 box refinement of the custom-YOLO-to-YOLOE mask cascade"
    )
    parser.add_argument("--model", type=Path, default=Path("models/yolo-seg.pt"))
    parser.add_argument(
        "--refinement-model",
        type=Path,
        default=Path("models/yoloe-26s-seg-pf.pt"),
    )
    parser.add_argument("--sam-model", type=Path, default=Path("models/sam2.1_t.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("data/openimages-generic"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sam-image-size", type=int, default=1024)
    parser.add_argument(
        "--skip-sam",
        action="store_true",
        help="Extract proposal-source features without running SAM2 refinement",
    )
    parser.add_argument(
        "--box-padding-fraction",
        type=float,
        default=0.0,
        help="Expand each proposal box by this fraction of its width and height",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/sam2-box-refinement.benchmark.json"),
    )
    return parser


def _choose_proposal(
    primary: SelectedMask | None,
    fallback: SelectedMask | None,
    width: int,
    height: int,
) -> tuple[np.ndarray | None, str]:
    needs_fallback = (
        primary is None
        or primary.confidence < 0.25
        or primary.quality_score < 0.25
        or primary.area_fraction < 0.03
    )
    selected = primary
    source = "trained-yolo"
    containment_accepted = False
    if (
        needs_fallback
        and fallback is not None
        and (primary is None or fallback.quality_score >= primary.quality_score)
    ):
        if primary is None:
            selected, source = fallback, "yoloe-refinement"
        else:
            primary_mask = _resize_bool_mask(primary.mask, width, height)
            fallback_mask = _resize_bool_mask(fallback.mask, width, height)
            containment, expansion = mask_containment_and_expansion(
                primary_mask,
                fallback_mask,
            )
            if containment >= 0.8 and 1.15 <= expansion <= 20.0:
                selected, source = fallback, "yoloe-refinement"
                containment_accepted = True
    if primary is not None and fallback is not None and not containment_accepted:
        primary_mask = _resize_bool_mask(primary.mask, width, height)
        fallback_mask = _resize_bool_mask(fallback.mask, width, height)
        _, area_ratio = mask_containment_and_expansion(primary_mask, fallback_mask)
        compelling_competitor = (
            fallback.confidence - primary.confidence >= 0.5
            and primary.quality_score - fallback.quality_score <= 0.1
            and area_ratio <= 3.0
        )
        if compelling_competitor:
            selected, source = fallback, "yoloe-confidence-competitor"
    if selected is None:
        return None, "rejected"
    return _resize_bool_mask(selected.mask, width, height), source


def _mask_bbox(mask: np.ndarray, padding_fraction: float) -> list[float] | None:
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return None
    height, width = mask.shape
    x_min = int(columns.min())
    x_max = int(columns.max())
    y_min = int(rows.min())
    y_max = int(rows.max())
    padding_x = round((x_max - x_min + 1) * padding_fraction)
    padding_y = round((y_max - y_min + 1) * padding_fraction)
    return [
        float(max(0, x_min - padding_x)),
        float(max(0, y_min - padding_y)),
        float(min(width - 1, x_max + padding_x)),
        float(min(height - 1, y_max + padding_y)),
    ]


def _geometry_features(mask: np.ndarray | None) -> dict[str, float]:
    if mask is None or not np.any(mask):
        return {
            "center_x": 0.5,
            "center_y": 0.5,
            "center_distance": 1.0,
            "bbox_area_fraction": 0.0,
            "bbox_fill_fraction": 0.0,
            "edge_coverage": 0.0,
        }
    height, width = mask.shape
    rows, columns = np.nonzero(mask)
    center_x = float(columns.mean() / max(1, width - 1))
    center_y = float(rows.mean() / max(1, height - 1))
    center_distance = min(1.0, float(np.hypot(center_x - 0.5, center_y - 0.5) / np.sqrt(0.5)))
    bbox_pixels = int((columns.max() - columns.min() + 1) * (rows.max() - rows.min() + 1))
    mask_pixels = int(rows.size)
    edge_coverage = float(
        (mask[0, :].mean() + mask[-1, :].mean() + mask[:, 0].mean() + mask[:, -1].mean()) / 4.0
    )
    return {
        "center_x": center_x,
        "center_y": center_y,
        "center_distance": center_distance,
        "bbox_area_fraction": bbox_pixels / mask.size,
        "bbox_fill_fraction": mask_pixels / bbox_pixels,
        "edge_coverage": edge_coverage,
    }


def _summary(values: list[float]) -> dict[str, float]:
    scores = np.asarray(values, dtype=np.float64)
    return {
        "mean_iou": float(scores.mean()),
        "median_iou": float(np.median(scores)),
        "iou50_rate": float(np.count_nonzero(scores >= 0.5) / scores.size),
        "iou75_rate": float(np.count_nonzero(scores >= 0.75) / scores.size),
    }


def _gate_summary(
    rows: list[dict[str, Any]],
    *,
    minimum_confidence: float,
    minimum_agreement: float,
    minimum_area_ratio: float,
    maximum_area_ratio: float,
) -> dict[str, Any]:
    chosen: list[float] = []
    refined = 0
    for row in rows:
        use_refinement = (
            row["sam_available"]
            and row["sam_confidence"] >= minimum_confidence
            and row["proposal_sam_iou"] >= minimum_agreement
            and minimum_area_ratio <= row["sam_area_ratio"] <= maximum_area_ratio
        )
        chosen.append(row["sam_iou"] if use_refinement else row["proposal_iou"])
        refined += int(use_refinement)
    return {
        "minimum_sam_confidence": minimum_confidence,
        "minimum_proposal_sam_iou": minimum_agreement,
        "minimum_sam_area_ratio": minimum_area_ratio,
        "maximum_sam_area_ratio": maximum_area_ratio,
        "refined_images": refined,
        **_summary(chosen),
    }


def _sweep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    ratio_ranges = ((0.0, 100.0), (0.6, 1.6), (0.75, 1.35), (0.85, 1.2))
    for confidence in (0.0, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99):
        for agreement in (0.0, 0.5, 0.7, 0.8, 0.9):
            for minimum_ratio, maximum_ratio in ratio_ranges:
                configs.append(
                    _gate_summary(
                        rows,
                        minimum_confidence=confidence,
                        minimum_agreement=agreement,
                        minimum_area_ratio=minimum_ratio,
                        maximum_area_ratio=maximum_ratio,
                    )
                )
    return configs


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.sample_size < 100:
        raise ValueError("The box-refinement benchmark requires at least 100 images")
    if args.sam_image_size <= 0:
        raise ValueError("SAM image size must be positive")
    if not 0.0 <= args.box_padding_fraction <= 1.0:
        raise ValueError("Box padding fraction must be between zero and one")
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

    try:
        from ultralytics import SAM, YOLO
    except ImportError as error:
        raise RuntimeError("Install the YOLO dependencies before benchmarking") from error
    primary_model = YOLO(str(args.model))
    refinement_model = YOLO(str(args.refinement_model))
    sam_model = None if args.skip_sam else SAM(str(args.sam_model))
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, image_path in enumerate(chosen, start=1):
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read sampled image: {image_path}")
        height, width = frame.shape[:2]
        label_path = (label_root / image_path.relative_to(image_root)).with_suffix(".txt")
        target = largest_label_mask(label_path, (height, width))

        primary_batch: Any = primary_model.predict(
            source=frame,
            imgsz=640,
            conf=0.15,
            device=args.device,
            verbose=False,
            max_det=100,
        )
        primary_result = primary_batch[0]
        fallback_batch: Any = refinement_model.predict(
            source=frame,
            imgsz=640,
            conf=0.05,
            device=args.device,
            verbose=False,
            max_det=100,
        )
        fallback_result = fallback_batch[0]
        primary_masks, primary_confidences = _prediction_arrays(primary_result)
        fallback_masks, fallback_confidences = _prediction_arrays(fallback_result)
        primary = select_mask(primary_masks, primary_confidences, 0.15, "largest")
        fallback = select_mask(fallback_masks, fallback_confidences, 0.05, "salient")
        primary_mask = (
            _resize_bool_mask(primary.mask, width, height) if primary is not None else None
        )
        fallback_mask = (
            _resize_bool_mask(fallback.mask, width, height) if fallback is not None else None
        )
        primary_iou = binary_iou(primary_mask, target) if primary_mask is not None else 0.0
        fallback_iou = binary_iou(fallback_mask, target) if fallback_mask is not None else 0.0
        if primary_mask is not None and fallback_mask is not None:
            source_iou = binary_iou(primary_mask, fallback_mask)
            source_containment, source_expansion = mask_containment_and_expansion(
                primary_mask,
                fallback_mask,
            )
            fallback_containment, _ = mask_containment_and_expansion(
                fallback_mask,
                primary_mask,
            )
        else:
            source_iou = 0.0
            source_containment = 0.0
            fallback_containment = 0.0
            source_expansion = 0.0
        primary_geometry = _geometry_features(primary_mask)
        fallback_geometry = _geometry_features(fallback_mask)
        proposal, source = _choose_proposal(primary, fallback, width, height)
        proposal_iou = binary_iou(proposal, target) if proposal is not None else 0.0

        sam_mask: np.ndarray | None = None
        sam_confidence = 0.0
        bbox = _mask_bbox(proposal, args.box_padding_fraction) if proposal is not None else None
        if bbox is not None and sam_model is not None:
            sam_result = sam_model.predict(
                source=frame,
                bboxes=[bbox],
                imgsz=args.sam_image_size,
                conf=0.25,
                device=args.device,
                verbose=False,
                max_det=10,
            )[0]
            sam_masks, sam_confidences = _prediction_arrays(sam_result)
            selected_sam = select_mask(sam_masks, sam_confidences, 0.0, "confidence")
            if selected_sam is not None:
                sam_mask = _resize_bool_mask(selected_sam.mask, width, height)
                sam_confidence = selected_sam.confidence

        if proposal is not None and sam_mask is not None:
            proposal_sam_iou = binary_iou(proposal, sam_mask)
            proposal_pixels = int(np.count_nonzero(proposal))
            sam_area_ratio = int(np.count_nonzero(sam_mask)) / proposal_pixels
            sam_iou = binary_iou(sam_mask, target)
        else:
            proposal_sam_iou = 0.0
            sam_area_ratio = 0.0
            sam_iou = 0.0
        rows.append(
            {
                "image": image_path.name,
                "primary_iou": primary_iou,
                "fallback_iou": fallback_iou,
                "primary_confidence": primary.confidence if primary is not None else 0.0,
                "primary_quality": primary.quality_score if primary is not None else 0.0,
                "primary_area_fraction": primary.area_fraction if primary is not None else 0.0,
                "fallback_confidence": fallback.confidence if fallback is not None else 0.0,
                "fallback_quality": fallback.quality_score if fallback is not None else 0.0,
                "fallback_area_fraction": fallback.area_fraction if fallback is not None else 0.0,
                "source_iou": source_iou,
                "source_containment": source_containment,
                "fallback_containment": fallback_containment,
                "source_expansion": source_expansion,
                **{f"primary_{key}": value for key, value in primary_geometry.items()},
                **{f"fallback_{key}": value for key, value in fallback_geometry.items()},
                "proposal_source": source,
                "proposal_iou": proposal_iou,
                "sam_available": sam_mask is not None,
                "sam_iou": sam_iou,
                "sam_confidence": sam_confidence,
                "proposal_sam_iou": proposal_sam_iou,
                "sam_area_ratio": sam_area_ratio,
            }
        )
        if index % 10 == 0 or index == len(chosen):
            print(f"Evaluated {index}/{len(chosen)} images", flush=True)

    configs = _sweep(rows)
    best = max(
        configs,
        key=lambda row: (
            float(row["mean_iou"]),
            float(row["iou50_rate"]),
            -int(row["refined_images"]),
        ),
    )
    oracle = [max(row["proposal_iou"], row["sam_iou"]) for row in rows]
    source_oracle = [max(row["primary_iou"], row["fallback_iou"]) for row in rows]
    all_candidate_oracle = [
        max(row["primary_iou"], row["fallback_iou"], row["sam_iou"]) for row in rows
    ]
    deployed_gate = _gate_summary(
        rows,
        minimum_confidence=0.0,
        minimum_agreement=0.5,
        minimum_area_ratio=0.85,
        maximum_area_ratio=1.2,
    )
    return {
        "primary_model": str(args.model.resolve()),
        "refinement_model": str(args.refinement_model.resolve()),
        "sam_model": None if args.skip_sam else str(args.sam_model.resolve()),
        "sam_skipped": args.skip_sam,
        "dataset": str(args.dataset.resolve()),
        "split": args.split,
        "sample_size": args.sample_size,
        "selection_seed": args.seed,
        "sam_image_size": args.sam_image_size,
        "box_padding_fraction": args.box_padding_fraction,
        "proposal_selection": {
            "primary_policy": "largest",
            "fallback_policy": "salient",
            "minimum_primary_containment": 0.8,
            "minimum_fallback_expansion": 1.15,
            "maximum_fallback_expansion": 20.0,
            "minimum_competing_confidence_advantage": 0.5,
            "maximum_competing_quality_deficit": 0.1,
            "maximum_competing_area_ratio": 3.0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "proposal_baseline": _summary([row["proposal_iou"] for row in rows]),
        "always_sam": _summary([row["sam_iou"] for row in rows]),
        "oracle": _summary(oracle),
        "source_oracle": _summary(source_oracle),
        "all_candidate_oracle": _summary(all_candidate_oracle),
        "deployed_gate": deployed_gate,
        "best": best,
        "configs": configs,
        "images": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Proposal baseline: {report['proposal_baseline']}")
    print(f"Always SAM2 box refinement: {report['always_sam']}")
    print(f"Oracle: {report['oracle']}")
    print(f"Source oracle: {report['source_oracle']}")
    print(f"All-candidate oracle: {report['all_candidate_oracle']}")
    print(f"Deployed acceptance gate: {report['deployed_gate']}")
    print(f"Best acceptance gate: {report['best']}")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
