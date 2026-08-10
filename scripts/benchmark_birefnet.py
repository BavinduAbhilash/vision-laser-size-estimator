from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from size_estimator.training.benchmark import binary_iou, largest_label_mask
from size_estimator.training.dataset import IMAGE_SUFFIXES
from size_estimator.vision.hybrid_segmenter import HybridSegmenter
from size_estimator.vision.mask_processing import largest_component
from size_estimator.vision.mask_selection import mask_containment_and_expansion
from size_estimator.vision.yolo_segmenter import YoloSegmenter

MaskPolicy = Literal["all", "largest-component"]
DEFAULT_MODEL_ID = "ZhengPeng7/BiRefNet_lite"
DEFAULT_MODEL_REVISION = "7838f1c3472f827cd8ce13ab5ccc2ce48077360f"
DEFAULT_THRESHOLDS = tuple(round(value / 20, 2) for value in range(1, 20))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate category-agnostic BiRefNet foreground masks as a new proposal source"
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/openimages-generic"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--threshold",
        type=float,
        help="Frozen probability threshold; required for a held-out test split",
    )
    parser.add_argument(
        "--mask-policy",
        choices=("all", "largest-component"),
        help="Frozen mask policy; required for a held-out test split",
    )
    parser.add_argument(
        "--baseline-report",
        type=Path,
        help="Matching box-refinement report used to measure current-pipeline headroom",
    )
    parser.add_argument(
        "--agreement-primary-model",
        type=Path,
        help="Optional trained-YOLO weights used to record candidate/proposal mask agreement",
    )
    parser.add_argument(
        "--agreement-refinement-model",
        type=Path,
        help="Optional YOLOE weights used with the primary agreement model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/outputs/birefnet-candidate.benchmark.json"),
    )
    return parser


def _summary(values: Sequence[float]) -> dict[str, float]:
    scores = np.asarray(values, dtype=np.float64)
    if not scores.size:
        raise ValueError("Cannot summarize an empty score sequence")
    return {
        "mean_iou": float(scores.mean()),
        "median_iou": float(np.median(scores)),
        "iou50_rate": float(np.count_nonzero(scores >= 0.5) / scores.size),
        "iou75_rate": float(np.count_nonzero(scores >= 0.75) / scores.size),
    }


def _candidate_mask(
    probability: np.ndarray,
    threshold: float,
    policy: MaskPolicy,
) -> np.ndarray:
    binary = np.where(probability >= threshold, 255, 0).astype(np.uint8)
    if policy == "largest-component":
        binary = largest_component(binary)
    return binary.astype(bool)


def _mask_features(probability: np.ndarray, mask: np.ndarray) -> dict[str, float]:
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
            "background_probability": float(probability.mean()),
            "uncertain_fraction": float(np.mean((probability >= 0.4) & (probability <= 0.6))),
        }
    center_x = float(columns.mean() / max(1, width - 1))
    center_y = float(rows.mean() / max(1, height - 1))
    bbox_pixels = int((columns.max() - columns.min() + 1) * (rows.max() - rows.min() + 1))
    background = probability[~mask]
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
        "edge_coverage": float(
            (mask[0, :].mean() + mask[-1, :].mean() + mask[:, 0].mean() + mask[:, -1].mean()) / 4.0
        ),
        "foreground_probability": float(probability[mask].mean()),
        "background_probability": float(background.mean()) if background.size else 0.0,
        "uncertain_fraction": float(np.mean((probability >= 0.4) & (probability <= 0.6))),
    }


def _agreement_features(current_mask: np.ndarray, candidate_mask: np.ndarray) -> dict[str, float]:
    current = current_mask > 0
    candidate = candidate_mask > 0
    if not np.any(current) or not np.any(candidate):
        return {
            "current_candidate_iou": 0.0,
            "current_contained_by_candidate": 0.0,
            "candidate_contained_by_current": 0.0,
            "candidate_current_area_ratio": 0.0,
        }
    current_containment, area_ratio = mask_containment_and_expansion(current, candidate)
    candidate_containment, _ = mask_containment_and_expansion(candidate, current)
    return {
        "current_candidate_iou": binary_iou(current, candidate),
        "current_contained_by_candidate": current_containment,
        "candidate_contained_by_current": candidate_containment,
        "candidate_current_area_ratio": area_ratio,
    }


def _deployed_iou(row: Mapping[str, Any], gate: Mapping[str, Any]) -> float:
    use_refinement = (
        bool(row["sam_available"])
        and float(row["sam_confidence"]) >= float(gate["minimum_sam_confidence"])
        and float(row["proposal_sam_iou"]) >= float(gate["minimum_proposal_sam_iou"])
        and float(gate["minimum_sam_area_ratio"])
        <= float(row["sam_area_ratio"])
        <= float(gate["maximum_sam_area_ratio"])
    )
    return float(row["sam_iou"] if use_refinement else row["proposal_iou"])


def _load_baseline(
    report_path: Path | None,
    *,
    split: str,
    sample_size: int,
    seed: int,
    image_names: Sequence[str],
) -> dict[str, float] | None:
    if report_path is None:
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {
        "split": split,
        "sample_size": sample_size,
        "selection_seed": seed,
    }
    mismatches = [
        f"{key}={report.get(key)!r} (expected {value!r})"
        for key, value in expected.items()
        if report.get(key) != value
    ]
    rows = cast(list[dict[str, Any]], report.get("images", []))
    if len(rows) != sample_size:
        mismatches.append(f"images={len(rows)!r} (expected {sample_size!r})")
    row_names = [str(row.get("image")) for row in rows]
    if sorted(row_names) != sorted(image_names):
        mismatches.append("sampled image names do not match")
    if mismatches:
        raise ValueError("Baseline report mismatch: " + "; ".join(mismatches))
    gate = cast(dict[str, Any], report["deployed_gate"])
    return {str(row["image"]): _deployed_iou(row, gate) for row in rows}


def _selected_config(
    configs: Sequence[Mapping[str, Any]],
    *,
    threshold: float | None,
    mask_policy: str | None,
) -> Mapping[str, Any]:
    if threshold is not None and mask_policy is not None:
        for config in configs:
            if (
                abs(float(config["threshold"]) - threshold) < 1e-9
                and config["mask_policy"] == mask_policy
            ):
                return config
        raise ValueError("The requested threshold and mask policy were not evaluated")
    return max(
        configs,
        key=lambda config: (
            float(config["mean_iou"]),
            float(config["iou50_rate"]),
            float(config["iou75_rate"]),
        ),
    )


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.sample_size < 100:
        raise ValueError("The BiRefNet benchmark requires at least 100 images")
    if args.image_size <= 0:
        raise ValueError("Image size must be positive")
    if (args.threshold is None) != (args.mask_policy is None):
        raise ValueError("Threshold and mask policy must be provided together")
    agreement_paths = (args.agreement_primary_model, args.agreement_refinement_model)
    if (agreement_paths[0] is None) != (agreement_paths[1] is None):
        raise ValueError("Both agreement model paths must be provided together")
    if agreement_paths[0] is not None and args.threshold is None:
        raise ValueError("Agreement extraction requires a frozen threshold and mask policy")
    if args.split == "test" and args.threshold is None:
        raise ValueError("Held-out test evaluation requires a frozen threshold and mask policy")
    if args.threshold is not None and not 0.0 < args.threshold < 1.0:
        raise ValueError("Threshold must be between zero and one")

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
    baseline = _load_baseline(
        args.baseline_report,
        split=args.split,
        sample_size=args.sample_size,
        seed=args.seed,
        image_names=image_names,
    )

    try:
        import torch
        import torch.nn.functional as functional
        from PIL import Image
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation
    except ImportError as error:
        raise RuntimeError(
            "Install the BiRefNet benchmark dependencies: transformers, timm, kornia, "
            "einops, scipy, scikit-image, and accelerate"
        ) from error

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    use_half = device.type == "cuda"
    model = AutoModelForImageSegmentation.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    if use_half:
        model.half()
    agreement_segmenter: HybridSegmenter | None = None
    if args.agreement_primary_model is not None and args.agreement_refinement_model is not None:
        agreement_segmenter = HybridSegmenter(
            YoloSegmenter(
                model_path=args.agreement_primary_model,
                confidence_threshold=0.15,
                device=args.device,
                image_size=640,
                selection_policy="largest",
            ),
            YoloSegmenter(
                model_path=args.agreement_refinement_model,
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
        agreement_segmenter.load()
    transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    thresholds = (float(args.threshold),) if args.threshold is not None else DEFAULT_THRESHOLDS
    policies: tuple[MaskPolicy, ...] = (
        (cast(MaskPolicy, args.mask_policy),)
        if args.mask_policy is not None
        else ("all", "largest-component")
    )
    config_ious: dict[tuple[float, MaskPolicy], list[float]] = {
        (threshold, policy): [] for threshold in thresholds for policy in policies
    }
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, image_path in enumerate(chosen, start=1):
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        width, height = image.size
        label_path = (label_root / image_path.relative_to(image_root)).with_suffix(".txt")
        target = largest_label_mask(label_path, (height, width))
        tensor = transform(image).unsqueeze(0).to(device)
        if use_half:
            tensor = tensor.half()
        with torch.inference_mode():
            prediction = model(tensor)[-1].sigmoid()
            prediction = functional.interpolate(
                prediction,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        probability = np.asarray(prediction[0, 0].float().cpu().numpy(), dtype=np.float32)
        current_mask: np.ndarray | None = None
        current_iou: float | None = None
        current_source: str | None = None
        if agreement_segmenter is not None:
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not read sampled image: {image_path}")
            agreement_result = agreement_segmenter.segment(cast(NDArray[np.uint8], frame))
            current_mask = agreement_result.mask
            current_iou = binary_iou(current_mask > 0, target)
            current_source = agreement_result.model_source
        image_scores: dict[str, float] = {}
        image_features: dict[str, dict[str, float]] = {}
        for threshold in thresholds:
            for policy in policies:
                mask = _candidate_mask(probability, threshold, policy)
                iou = binary_iou(mask, target)
                config_ious[(threshold, policy)].append(iou)
                config_key = f"{policy}@{threshold:.2f}"
                image_scores[config_key] = iou
                image_features[config_key] = _mask_features(probability, mask)
                if current_mask is not None:
                    image_features[config_key].update(_agreement_features(current_mask, mask))
        rows.append(
            {
                "image": image_path.name,
                "probability_mean": float(probability.mean()),
                "probability_max": float(probability.max()),
                "agreement_current_iou": current_iou,
                "agreement_current_source": current_source,
                "scores": image_scores,
                "features": image_features,
            }
        )
        if index % 10 == 0 or index == len(chosen):
            print(f"Evaluated {index}/{len(chosen)} images", flush=True)

    configs = [
        {
            "threshold": threshold,
            "mask_policy": policy,
            **_summary(values),
        }
        for (threshold, policy), values in config_ious.items()
    ]
    selected = _selected_config(
        configs,
        threshold=args.threshold,
        mask_policy=args.mask_policy,
    )
    selected_key = f"{selected['mask_policy']}@{float(selected['threshold']):.2f}"
    selected_ious = [float(row["scores"][selected_key]) for row in rows]
    for row, candidate_iou in zip(rows, selected_ious, strict=True):
        row["candidate_iou"] = candidate_iou
        row["candidate_features"] = row.pop("features")[selected_key]

    baseline_summary: dict[str, Any] | None = None
    if baseline is not None:
        baseline_ious = [baseline[row["image"]] for row in rows]
        oracle_ious = [
            max(current_iou, candidate_iou)
            for current_iou, candidate_iou in zip(baseline_ious, selected_ious, strict=True)
        ]
        for row, current_iou in zip(rows, baseline_ious, strict=True):
            row["current_deployed_iou"] = current_iou
        baseline_summary = {
            "report": str(args.baseline_report.resolve()),
            "current_deployed": _summary(baseline_ious),
            "current_plus_candidate_oracle": _summary(oracle_ious),
            "candidate_wins": sum(
                candidate_iou > current_iou
                for current_iou, candidate_iou in zip(
                    baseline_ious,
                    selected_ious,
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
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "dataset": str(args.dataset.resolve()),
        "split": args.split,
        "sample_size": args.sample_size,
        "selection_seed": args.seed,
        "image_size": args.image_size,
        "device": str(device),
        "half_precision": use_half,
        "agreement_primary_model": (
            None
            if args.agreement_primary_model is None
            else str(args.agreement_primary_model.resolve())
        ),
        "agreement_refinement_model": (
            None
            if args.agreement_refinement_model is None
            else str(args.agreement_refinement_model.resolve())
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "selection_source": "frozen-cli" if args.threshold is not None else "split-sweep",
        "selected": dict(selected),
        "baseline": baseline_summary,
        "agreement_current": _summary(agreement_ious) if agreement_ious else None,
        "configs": configs,
        "images": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected candidate: {report['selected']}")
    if report["baseline"] is not None:
        print(f"Current pipeline and candidate oracle: {report['baseline']}")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
