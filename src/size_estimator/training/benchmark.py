from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from size_estimator.training.dataset import IMAGE_SUFFIXES
from size_estimator.vision.mask_selection import (
    SelectedMask,
    SelectionPolicy,
    mask_containment_and_expansion,
    select_mask,
)

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    image_size: int
    confidence_threshold: float
    selection_policy: SelectionPolicy


@dataclass(slots=True)
class _Accumulator:
    ious: list[float]
    selected_confidences: list[float]


@dataclass(frozen=True, slots=True)
class HybridBenchmarkConfig:
    trigger_confidence: float
    trigger_quality: float
    fallback_policy: SelectionPolicy
    minimum_primary_containment: float = 0.0


@dataclass(slots=True)
class _HybridAccumulator:
    ious: list[float]
    sources: dict[str, int]


def benchmark_main_object_selection(
    model_path: Path,
    dataset_root: Path,
    *,
    split: str = "val",
    sample_size: int = 200,
    seed: int = 2026,
    image_sizes: tuple[int, ...] = (640, 960),
    confidence_thresholds: tuple[float, ...] = (0.025, 0.05, 0.1, 0.15, 0.2, 0.25),
    selection_policies: tuple[SelectionPolicy, ...] = (
        "largest",
        "confidence",
        "balanced",
        "salient",
    ),
    device: str = "0",
) -> dict[str, Any]:
    """Benchmark fixed-threshold main-object masks on a seeded labeled web-image sample."""
    _validate_options(sample_size, image_sizes, confidence_thresholds)
    image_directory = dataset_root / "images" / split
    label_directory = dataset_root / "labels" / split
    images = sorted(
        path
        for path in image_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < sample_size:
        raise ValueError(f"Requested {sample_size} images but split '{split}' has {len(images)}")
    chosen = sorted(random.Random(seed).sample(images, sample_size))
    missing_labels = [
        image
        for image in chosen
        if not (label_directory / image.relative_to(image_directory)).with_suffix(".txt").is_file()
    ]
    if missing_labels:
        raise ValueError(f"Missing label for sampled image: {missing_labels[0]}")

    try:
        from ultralytics import SAM, YOLO
    except ImportError as error:
        raise RuntimeError("Install the YOLO dependencies before benchmarking.") from error

    model = SAM(str(model_path)) if "sam" in model_path.stem.lower() else YOLO(str(model_path))
    configs = tuple(
        BenchmarkConfig(image_size, threshold, policy)
        for image_size in image_sizes
        for threshold in confidence_thresholds
        for policy in selection_policies
    )
    accumulators = {config: _Accumulator([], []) for config in configs}
    inference_seconds: dict[int, float] = {}
    minimum_confidence = min(confidence_thresholds)

    for image_size in image_sizes:
        started = time.perf_counter()
        evaluated = 0
        for image_path in chosen:
            prediction_batch: Any = model.predict(
                source=str(image_path),
                imgsz=image_size,
                conf=minimum_confidence,
                device=device,
                verbose=False,
                max_det=100,
            )
            result = prediction_batch[0]
            masks, confidences = _prediction_arrays(result)
            mask_shape = masks.shape[1:] if masks.size else _fallback_mask_shape(result, image_size)
            label_path = (label_directory / image_path.relative_to(image_directory)).with_suffix(
                ".txt"
            )
            target = largest_label_mask(label_path, mask_shape)
            binary_masks = masks >= 0.5
            for threshold in confidence_thresholds:
                for policy in selection_policies:
                    config = BenchmarkConfig(image_size, threshold, policy)
                    selected = select_primary_mask(binary_masks, confidences, threshold, policy)
                    accumulator = accumulators[config]
                    if selected is None:
                        accumulator.ious.append(0.0)
                        continue
                    mask, confidence = selected
                    accumulator.ious.append(binary_iou(mask, target))
                    accumulator.selected_confidences.append(confidence)
            evaluated += 1
        if evaluated != sample_size:
            raise RuntimeError(f"Model returned {evaluated} results for {sample_size} images")
        inference_seconds[image_size] = time.perf_counter() - started

    summaries = [
        _summarize(config, accumulators[config], sample_size, inference_seconds[config.image_size])
        for config in configs
    ]
    best = max(
        summaries,
        key=lambda row: (
            float(row["mean_iou"]),
            float(row["iou50_rate"]),
            -float(row["inference_ms_per_image"]),
        ),
    )
    return {
        "model": str(model_path.resolve()),
        "dataset_root": str(dataset_root.resolve()),
        "source": "Open Images V7 validation instance-segmentation masks",
        "split": split,
        "selection_seed": seed,
        "sample_size": sample_size,
        "sampled_images": [path.name for path in chosen],
        "configs": summaries,
        "best": best,
    }


def benchmark_hybrid_main_object_selection(
    primary_model_path: Path,
    fallback_model_path: Path,
    dataset_root: Path,
    *,
    split: str = "val",
    sample_size: int = 100,
    seed: int = 2026,
    trigger_confidences: tuple[float, ...] = (0.18, 0.2, 0.25, 0.3, 0.35),
    trigger_qualities: tuple[float, ...] = (0.2, 0.25, 0.3),
    fallback_policies: tuple[SelectionPolicy, ...] = ("balanced", "salient"),
    minimum_primary_containments: tuple[float, ...] = (0.0,),
    fallback_image_size: int = 1024,
    fallback_confidence_threshold: float = 0.8,
    minimum_expansion: float = 1.15,
    maximum_expansion: float = 20.0,
    device: str = "0",
) -> dict[str, Any]:
    """Tune a primary-to-fallback mask decision on the same labeled images."""
    _validate_options(sample_size, (640, fallback_image_size), trigger_confidences)
    if not trigger_qualities or any(not 0.0 < value <= 1.0 for value in trigger_qualities):
        raise ValueError("Trigger qualities must be inside (0, 1]")
    if not 0.0 < fallback_confidence_threshold <= 1.0:
        raise ValueError("Fallback confidence must be inside (0, 1]")
    if not minimum_primary_containments or any(
        not 0.0 <= value <= 1.0 for value in minimum_primary_containments
    ):
        raise ValueError("Minimum containments must be inside [0, 1]")
    if minimum_expansion <= 0.0 or maximum_expansion < minimum_expansion:
        raise ValueError("Fallback expansion bounds are invalid")
    image_directory = dataset_root / "images" / split
    label_directory = dataset_root / "labels" / split
    images = sorted(
        path
        for path in image_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < sample_size:
        raise ValueError(f"Requested {sample_size} images but split '{split}' has {len(images)}")
    chosen = sorted(random.Random(seed).sample(images, sample_size))

    try:
        from ultralytics import SAM, YOLO
    except ImportError as error:
        raise RuntimeError("Install the YOLO dependencies before benchmarking.") from error
    primary_model = YOLO(str(primary_model_path))
    fallback_model = (
        SAM(str(fallback_model_path))
        if "sam" in fallback_model_path.stem.lower()
        else YOLO(str(fallback_model_path))
    )
    configs = tuple(
        HybridBenchmarkConfig(confidence, quality, policy, containment)
        for confidence in trigger_confidences
        for quality in trigger_qualities
        for policy in fallback_policies
        for containment in minimum_primary_containments
    )
    accumulators = {config: _HybridAccumulator([], {}) for config in configs}
    started = time.perf_counter()

    for image_path in chosen:
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read sampled image: {image_path}")
        height, width = frame.shape[:2]
        label_path = (label_directory / image_path.relative_to(image_directory)).with_suffix(".txt")
        target = largest_label_mask(label_path, (height, width))
        primary_batch: Any = primary_model.predict(
            source=frame,
            imgsz=640,
            conf=0.15,
            device=device,
            verbose=False,
            max_det=100,
        )
        primary_result = primary_batch[0]
        fallback_batch: Any = fallback_model.predict(
            source=frame,
            imgsz=fallback_image_size,
            conf=min(0.25, fallback_confidence_threshold),
            device=device,
            verbose=False,
            max_det=100,
        )
        fallback_result = fallback_batch[0]
        primary_masks, primary_confidences = _prediction_arrays(primary_result)
        fallback_masks, fallback_confidences = _prediction_arrays(fallback_result)
        primary = select_mask(primary_masks, primary_confidences, 0.15, "largest")
        fallbacks = {
            policy: select_mask(
                fallback_masks,
                fallback_confidences,
                fallback_confidence_threshold,
                policy,
            )
            for policy in fallback_policies
        }
        for config in configs:
            fallback = fallbacks[config.fallback_policy]
            selected, source = _hybrid_decision(primary, fallback, config)
            selected, source = _apply_containment_gate(
                primary,
                fallback,
                selected,
                source,
                config,
                width,
                height,
                minimum_expansion,
                maximum_expansion,
            )
            accumulator = accumulators[config]
            accumulator.sources[source] = accumulator.sources.get(source, 0) + 1
            if selected is None:
                accumulator.ious.append(0.0)
                continue
            selected_mask = _resize_bool_mask(selected.mask, width, height)
            accumulator.ious.append(binary_iou(selected_mask, target))

    elapsed = time.perf_counter() - started
    summaries = [
        _summarize_hybrid(config, accumulators[config], sample_size, elapsed) for config in configs
    ]
    best = max(
        summaries,
        key=lambda row: (
            float(row["mean_iou"]),
            float(row["iou50_rate"]),
            float(row["minimum_primary_containment"]),
        ),
    )
    return {
        "primary_model": str(primary_model_path.resolve()),
        "fallback_model": str(fallback_model_path.resolve()),
        "dataset_root": str(dataset_root.resolve()),
        "source": "Open Images V7 validation instance-segmentation masks",
        "split": split,
        "selection_seed": seed,
        "sample_size": sample_size,
        "fallback_image_size": fallback_image_size,
        "fallback_confidence_threshold": fallback_confidence_threshold,
        "minimum_primary_containments": list(minimum_primary_containments),
        "minimum_expansion": minimum_expansion,
        "maximum_expansion": maximum_expansion,
        "sampled_images": [path.name for path in chosen],
        "configs": summaries,
        "best": best,
    }


def largest_label_mask(label_path: Path, shape: tuple[int, int]) -> BoolArray:
    polygons: list[FloatArray] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        try:
            coordinates = np.asarray([float(value) for value in values[1:]], dtype=np.float32)
        except ValueError:
            continue
        if coordinates.size < 6 or coordinates.size % 2:
            continue
        polygons.append(coordinates.reshape(-1, 2))
    if not polygons:
        raise ValueError(f"No valid polygon in label: {label_path}")
    polygon = max(polygons, key=lambda points: abs(float(cv2.contourArea(points))))
    height, width = shape
    scaled = np.rint(polygon * np.asarray([width - 1, height - 1], dtype=np.float32)).astype(
        np.int32
    )
    target = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(target, [scaled], 1)
    return target.astype(bool)


def select_primary_mask(
    masks: NDArray[np.bool_] | FloatArray,
    confidences: FloatArray,
    threshold: float,
    policy: SelectionPolicy,
) -> tuple[BoolArray, float] | None:
    selected = select_mask(masks, confidences, threshold, policy)
    return None if selected is None else (selected.mask, selected.confidence)


def binary_iou(first: BoolArray, second: BoolArray) -> float:
    intersection = int(np.count_nonzero(first & second))
    union = int(np.count_nonzero(first | second))
    return intersection / union if union else 0.0


def _prediction_arrays(result: Any) -> tuple[FloatArray, FloatArray]:
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return (
            np.empty((0, 0, 0), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    masks = np.asarray(result.masks.data.cpu().numpy(), dtype=np.float32)
    confidences = np.asarray(result.boxes.conf.cpu().numpy(), dtype=np.float32)
    return masks, confidences


def _fallback_mask_shape(result: Any, image_size: int) -> tuple[int, int]:
    original_height, original_width = result.orig_shape
    scale = image_size / max(original_height, original_width)
    return max(1, round(original_height * scale)), max(1, round(original_width * scale))


def _summarize(
    config: BenchmarkConfig,
    accumulator: _Accumulator,
    sample_size: int,
    inference_seconds: float,
) -> dict[str, float | int | str]:
    ious = np.asarray(accumulator.ious, dtype=np.float64)
    confidences = np.asarray(accumulator.selected_confidences, dtype=np.float64)
    return {
        "image_size": config.image_size,
        "confidence_threshold": config.confidence_threshold,
        "selection_policy": config.selection_policy,
        "detected_images": int(confidences.size),
        "detection_rate": float(confidences.size / sample_size),
        "mean_iou": float(ious.mean()),
        "median_iou": float(np.median(ious)),
        "iou50_rate": float(np.count_nonzero(ious >= 0.5) / sample_size),
        "iou25_rate": float(np.count_nonzero(ious >= 0.25) / sample_size),
        "mean_selected_confidence": float(confidences.mean()) if confidences.size else 0.0,
        "inference_ms_per_image": inference_seconds / sample_size * 1000.0,
    }


def _hybrid_decision(
    primary: SelectedMask | None,
    fallback: SelectedMask | None,
    config: HybridBenchmarkConfig,
) -> tuple[SelectedMask | None, str]:
    needs_fallback = (
        primary is None
        or primary.confidence < config.trigger_confidence
        or primary.quality_score < config.trigger_quality
        or primary.area_fraction < 0.03
    )
    selected, source = primary, "trained-yolo"
    if (
        needs_fallback
        and fallback is not None
        and (primary is None or fallback.quality_score >= primary.quality_score)
    ):
        selected, source = fallback, "fallback"
    if selected is None or selected.quality_score < 0.25:
        return None, "rejected"
    return selected, source


def _apply_containment_gate(
    primary: SelectedMask | None,
    fallback: SelectedMask | None,
    selected: SelectedMask | None,
    source: str,
    config: HybridBenchmarkConfig,
    width: int,
    height: int,
    minimum_expansion: float,
    maximum_expansion: float,
) -> tuple[SelectedMask | None, str]:
    if (
        source != "fallback"
        or primary is None
        or fallback is None
        or config.minimum_primary_containment <= 0.0
    ):
        return selected, source
    primary_mask = _resize_bool_mask(primary.mask, width, height)
    fallback_mask = _resize_bool_mask(fallback.mask, width, height)
    containment, expansion = mask_containment_and_expansion(primary_mask, fallback_mask)
    if containment < config.minimum_primary_containment or not (
        minimum_expansion <= expansion <= maximum_expansion
    ):
        return primary, "trained-yolo"
    return selected, source


def _resize_bool_mask(mask: BoolArray, width: int, height: int) -> BoolArray:
    if mask.shape == (height, width):
        return mask
    resized = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def _summarize_hybrid(
    config: HybridBenchmarkConfig,
    accumulator: _HybridAccumulator,
    sample_size: int,
    inference_seconds: float,
) -> dict[str, Any]:
    ious = np.asarray(accumulator.ious, dtype=np.float64)
    return {
        "trigger_confidence": config.trigger_confidence,
        "trigger_quality": config.trigger_quality,
        "fallback_policy": config.fallback_policy,
        "minimum_primary_containment": config.minimum_primary_containment,
        "mean_iou": float(ious.mean()),
        "median_iou": float(np.median(ious)),
        "iou50_rate": float(np.count_nonzero(ious >= 0.5) / sample_size),
        "iou25_rate": float(np.count_nonzero(ious >= 0.25) / sample_size),
        "source_counts": accumulator.sources,
        "inference_ms_per_image": inference_seconds / sample_size * 1000.0,
    }


def _validate_options(
    sample_size: int,
    image_sizes: tuple[int, ...],
    confidence_thresholds: tuple[float, ...],
) -> None:
    if sample_size < 100:
        raise ValueError("The optimization benchmark requires at least 100 images")
    if not image_sizes or any(size <= 0 for size in image_sizes):
        raise ValueError("Image sizes must be positive")
    if not confidence_thresholds or any(
        not 0.0 < threshold <= 1.0 for threshold in confidence_thresholds
    ):
        raise ValueError("Confidence thresholds must be inside (0, 1]")
