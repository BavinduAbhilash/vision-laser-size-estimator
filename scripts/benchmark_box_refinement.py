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

from size_estimator.training.benchmark import (
    _prediction_arrays,
    _resize_bool_mask,
    binary_iou,
    largest_label_mask,
)
from size_estimator.training.dataset import IMAGE_SUFFIXES
from size_estimator.vision.mask_processing import largest_component
from size_estimator.vision.mask_selection import (
    SelectedMask,
    mask_containment_and_expansion,
    mask_quality_score,
    select_mask,
)

CLIP_PROMPTS = (
    "the main subject of a photograph",
    "a foreground object",
    "background scenery",
    "a small secondary object",
    "an image fragment",
)
DEFAULT_SALIENCY_MODEL_REVISION = "678c37f9158280a2b3000b566ecd12bfbfd1a09c"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate SAM2 box refinement of the custom-YOLO-to-YOLOE mask cascade"
    )
    parser.add_argument("--model", type=Path, default=Path("models/yolo-seg.pt"))
    parser.add_argument("--primary-confidence", type=float, default=0.15)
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
        "--record-raw-candidates",
        action="store_true",
        help="Record observable features and target IoU for every raw YOLO/YOLOE mask",
    )
    parser.add_argument(
        "--clip-model-id",
        help="Optional CLIP checkpoint used to add semantic salience to raw candidate features",
    )
    parser.add_argument(
        "--clip-model-revision",
        default="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    )
    parser.add_argument("--clip-batch-size", type=int, default=64)
    parser.add_argument(
        "--saliency-model-id",
        help="Optional foreground-segmentation checkpoint used to rank raw candidates",
    )
    parser.add_argument(
        "--saliency-model-revision",
        default=DEFAULT_SALIENCY_MODEL_REVISION,
    )
    parser.add_argument("--saliency-image-size", type=int, default=512)
    parser.add_argument("--saliency-threshold", type=float, default=0.25)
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


def _raw_mask_oracle(
    masks: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
) -> float:
    if masks.ndim != 3 or not masks.shape[0]:
        return 0.0
    return max(binary_iou(_resize_bool_mask(mask > 0.5, width, height), target) for mask in masks)


def _normalized_descending_ranks(values: np.ndarray) -> np.ndarray:
    if not values.size:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks / max(1, values.size - 1)


def _shape_features(mask: np.ndarray) -> dict[str, float]:
    binary = np.where(mask, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"bbox_aspect_ratio": 0.0, "compactness": 0.0, "perimeter_fraction": 0.0}
    contour = max(contours, key=cv2.contourArea)
    _, _, bbox_width, bbox_height = cv2.boundingRect(contour)
    perimeter = float(cv2.arcLength(contour, closed=True))
    area = float(np.count_nonzero(mask))
    compactness = 4.0 * np.pi * area / (perimeter * perimeter) if perimeter else 0.0
    return {
        "bbox_aspect_ratio": min(20.0, bbox_width / max(1, bbox_height)),
        "compactness": min(1.0, compactness),
        "perimeter_fraction": perimeter / max(1.0, 2.0 * sum(mask.shape)),
    }


def _raw_candidate_rows(
    source: str,
    masks: np.ndarray,
    confidences: np.ndarray,
    other_masks: np.ndarray,
    other_confidences: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    current_proposal: np.ndarray | None,
) -> list[dict[str, Any]]:
    if masks.ndim != 3 or not masks.shape[0]:
        return []
    binary_masks = masks > 0.5
    areas = binary_masks.reshape(binary_masks.shape[0], -1).mean(axis=1)
    qualities = np.asarray(
        [
            mask_quality_score(mask, float(confidence))
            for mask, confidence in zip(binary_masks, confidences, strict=True)
        ],
        dtype=np.float64,
    )
    confidence_ranks = _normalized_descending_ranks(confidences.astype(np.float64))
    quality_ranks = _normalized_descending_ranks(qualities)
    area_ranks = _normalized_descending_ranks(areas)
    other_binary = other_masks > 0.5 if other_masks.ndim == 3 else np.empty((0, 0, 0), bool)
    other_qualities = np.asarray(
        [
            mask_quality_score(mask, float(confidence))
            for mask, confidence in zip(other_binary, other_confidences, strict=True)
        ],
        dtype=np.float64,
    )
    cross_width = 160
    cross_height = 160
    other_cross = [_resize_bool_mask(mask, cross_width, cross_height) for mask in other_binary]
    rows: list[dict[str, Any]] = []
    for index, mask in enumerate(binary_masks):
        resized = _resize_bool_mask(mask, width, height)
        cross = _resize_bool_mask(mask, cross_width, cross_height)
        cross_ious = np.asarray(
            [binary_iou(cross, other) for other in other_cross],
            dtype=np.float64,
        )
        if cross_ious.size:
            matching_index = int(np.argmax(cross_ious))
            matching_mask = other_cross[matching_index]
            cross_containment, cross_area_ratio = mask_containment_and_expansion(
                cross,
                matching_mask,
            )
            reverse_containment, _ = mask_containment_and_expansion(
                matching_mask,
                cross,
            )
            cross_confidence = float(other_confidences[matching_index])
            cross_quality = float(other_qualities[matching_index])
            cross_iou = float(cross_ious[matching_index])
        else:
            cross_containment = 0.0
            reverse_containment = 0.0
            cross_area_ratio = 0.0
            cross_confidence = 0.0
            cross_quality = 0.0
            cross_iou = 0.0
        if current_proposal is not None and np.any(current_proposal):
            proposal_iou = binary_iou(resized, current_proposal)
            proposal_containment, proposal_area_ratio = mask_containment_and_expansion(
                resized,
                current_proposal,
            )
            reverse_proposal_containment, _ = mask_containment_and_expansion(
                current_proposal,
                resized,
            )
        else:
            proposal_iou = 0.0
            proposal_containment = 0.0
            reverse_proposal_containment = 0.0
            proposal_area_ratio = 0.0
        geometry = _geometry_features(resized)
        rows.append(
            {
                "source": source,
                "candidate_index": index,
                "target_iou": binary_iou(resized, target),
                "confidence": float(confidences[index]),
                "quality": float(qualities[index]),
                "area_fraction": float(areas[index]),
                "confidence_rank": float(confidence_ranks[index]),
                "quality_rank": float(quality_ranks[index]),
                "area_rank": float(area_ranks[index]),
                "source_candidate_count": int(masks.shape[0]),
                "other_candidate_count": int(other_binary.shape[0]),
                "relative_confidence": float(
                    confidences[index] / max(1e-6, float(confidences.max()))
                ),
                "relative_quality": float(qualities[index] / max(1e-6, float(qualities.max()))),
                "relative_area": float(areas[index] / max(1e-6, float(areas.max()))),
                "cross_source_iou": cross_iou,
                "cross_source_containment": cross_containment,
                "cross_source_reverse_containment": reverse_containment,
                "cross_source_area_ratio": cross_area_ratio,
                "cross_source_confidence": cross_confidence,
                "cross_source_quality": cross_quality,
                "current_proposal_iou": proposal_iou,
                "current_proposal_containment": proposal_containment,
                "current_proposal_reverse_containment": reverse_proposal_containment,
                "current_proposal_area_ratio": proposal_area_ratio,
                "is_current_proposal": proposal_iou >= 0.999,
                **geometry,
                **_shape_features(resized),
            }
        )
    return rows


def _candidate_saliency_features(
    masks: Sequence[np.ndarray],
    probability: np.ndarray,
    saliency_mask: np.ndarray,
) -> list[dict[str, float]]:
    height, width = probability.shape
    foreground_area = int(np.count_nonzero(saliency_mask))
    features: list[dict[str, float]] = []
    for raw_mask in masks:
        candidate = _resize_bool_mask(raw_mask > 0.5, width, height)
        candidate_area = int(np.count_nonzero(candidate))
        if candidate_area and foreground_area:
            candidate_containment, saliency_area_ratio = mask_containment_and_expansion(
                candidate,
                saliency_mask,
            )
            saliency_containment, _ = mask_containment_and_expansion(
                saliency_mask,
                candidate,
            )
            agreement_iou = binary_iou(candidate, saliency_mask)
        else:
            candidate_containment = 0.0
            saliency_containment = 0.0
            saliency_area_ratio = 0.0
            agreement_iou = 0.0
        inside = probability[candidate]
        outside = probability[~candidate]
        inside_mean = float(inside.mean()) if inside.size else 0.0
        outside_mean = float(outside.mean()) if outside.size else 0.0
        features.append(
            {
                "saliency_iou": agreement_iou,
                "saliency_candidate_containment": candidate_containment,
                "saliency_reverse_containment": saliency_containment,
                "saliency_area_ratio": saliency_area_ratio,
                "saliency_probability_mean": inside_mean,
                "saliency_probability_contrast": inside_mean - outside_mean,
            }
        )
    return features


def _candidate_clip_images(frame: np.ndarray, masks: Sequence[np.ndarray]) -> list[Any]:
    from PIL import Image

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = frame.shape[:2]
    images: list[Any] = [Image.fromarray(rgb)]
    for raw_mask in masks:
        mask = _resize_bool_mask(raw_mask > 0.5, width, height)
        rows, columns = np.nonzero(mask)
        if not rows.size:
            empty = np.zeros((8, 8, 3), dtype=np.uint8)
            images.extend((Image.fromarray(empty), Image.fromarray(empty)))
            continue
        x_min = int(columns.min())
        x_max = int(columns.max())
        y_min = int(rows.min())
        y_max = int(rows.max())
        padding_x = max(2, round((x_max - x_min + 1) * 0.05))
        padding_y = max(2, round((y_max - y_min + 1) * 0.05))
        x_min = max(0, x_min - padding_x)
        x_max = min(width - 1, x_max + padding_x)
        y_min = max(0, y_min - padding_y)
        y_max = min(height - 1, y_max + padding_y)
        crop = rgb[y_min : y_max + 1, x_min : x_max + 1]
        crop_mask = mask[y_min : y_max + 1, x_min : x_max + 1]
        isolated = np.where(crop_mask[..., None], crop, 127).astype(np.uint8)
        images.extend((Image.fromarray(crop), Image.fromarray(isolated)))
    return images


def _pooled_clip_features(output: Any) -> Any:
    pooled = getattr(output, "pooler_output", None)
    if pooled is not None:
        return pooled
    if isinstance(output, tuple):
        return output[0]
    return output


def _clip_candidate_features(
    frame: np.ndarray,
    masks: Sequence[np.ndarray],
    model: Any,
    processor: Any,
    text_features: Any,
    device: Any,
    batch_size: int,
) -> list[dict[str, float]]:
    import torch

    images = _candidate_clip_images(frame, masks)
    encoded: list[Any] = []
    for start in range(0, len(images), batch_size):
        inputs = processor(images=images[start : start + batch_size], return_tensors="pt")
        pixels = inputs["pixel_values"].to(device)
        if device.type == "cuda":
            pixels = pixels.half()
        with torch.inference_mode():
            output = _pooled_clip_features(model.get_image_features(pixel_values=pixels))
            output = output / output.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        encoded.append(output)
    image_features = torch.cat(encoded, dim=0)
    full = image_features[0]
    scale = float(model.logit_scale.exp().detach().float().cpu())
    rows: list[dict[str, float]] = []
    for index in range(len(masks)):
        crop = image_features[1 + index * 2]
        isolated = image_features[2 + index * 2]
        crop_text = crop @ text_features.T
        isolated_text = isolated @ text_features.T
        crop_probabilities = torch.softmax(crop_text * scale, dim=0)
        isolated_probabilities = torch.softmax(isolated_text * scale, dim=0)
        rows.append(
            {
                "clip_crop_full_similarity": float((crop @ full).float().cpu()),
                "clip_isolated_full_similarity": float((isolated @ full).float().cpu()),
                "clip_crop_isolated_similarity": float((crop @ isolated).float().cpu()),
                "clip_crop_main_subject_similarity": float(crop_text[0].float().cpu()),
                "clip_isolated_main_subject_similarity": float(isolated_text[0].float().cpu()),
                "clip_crop_foreground_similarity": float(crop_text[1].float().cpu()),
                "clip_isolated_foreground_similarity": float(isolated_text[1].float().cpu()),
                "clip_crop_background_similarity": float(crop_text[2].float().cpu()),
                "clip_isolated_background_similarity": float(isolated_text[2].float().cpu()),
                "clip_crop_secondary_similarity": float(crop_text[3].float().cpu()),
                "clip_isolated_secondary_similarity": float(isolated_text[3].float().cpu()),
                "clip_crop_fragment_similarity": float(crop_text[4].float().cpu()),
                "clip_isolated_fragment_similarity": float(isolated_text[4].float().cpu()),
                "clip_crop_main_subject_probability": float(crop_probabilities[0].float().cpu()),
                "clip_isolated_main_subject_probability": float(
                    isolated_probabilities[0].float().cpu()
                ),
                "clip_crop_main_subject_margin": float(
                    (crop_text[0] - crop_text[2:].max()).float().cpu()
                ),
                "clip_isolated_main_subject_margin": float(
                    (isolated_text[0] - isolated_text[2:].max()).float().cpu()
                ),
            }
        )
    return rows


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
    if args.clip_batch_size <= 0:
        raise ValueError("CLIP batch size must be positive")
    if args.saliency_image_size <= 0:
        raise ValueError("Saliency image size must be positive")
    if not 0.0 < args.saliency_threshold < 1.0:
        raise ValueError("Saliency threshold must be between zero and one")
    if args.clip_model_id and not args.record_raw_candidates:
        raise ValueError("CLIP candidate features require --record-raw-candidates")
    if args.saliency_model_id and not args.record_raw_candidates:
        raise ValueError("Saliency candidate features require --record-raw-candidates")
    if not 0.0 <= args.box_padding_fraction <= 1.0:
        raise ValueError("Box padding fraction must be between zero and one")
    if not 0.0 < args.primary_confidence < 1.0:
        raise ValueError("Primary confidence must be between zero and one")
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
    clip_model: Any | None = None
    clip_processor: Any | None = None
    clip_text_features: Any | None = None
    clip_device: Any | None = None
    if args.clip_model_id:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        clip_device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
        clip_processor = CLIPProcessor.from_pretrained(
            args.clip_model_id,
            revision=args.clip_model_revision,
        )
        clip_model = cast(
            Any,
            CLIPModel.from_pretrained(
                args.clip_model_id,
                revision=args.clip_model_revision,
            ),
        )
        clip_model.to(clip_device)
        clip_model.eval()
        if clip_device.type == "cuda":
            clip_model.half()
        text_inputs = clip_processor(text=list(CLIP_PROMPTS), return_tensors="pt", padding=True)
        text_inputs = {key: value.to(clip_device) for key, value in text_inputs.items()}
        with torch.inference_mode():
            clip_text_features = _pooled_clip_features(clip_model.get_text_features(**text_inputs))
            clip_text_features = clip_text_features / clip_text_features.norm(
                dim=-1,
                keepdim=True,
            ).clamp_min(1e-12)
    saliency_model: Any | None = None
    saliency_transform: Any | None = None
    saliency_device: Any | None = None
    if args.saliency_model_id:
        import torch
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        saliency_device = torch.device(
            f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
        )
        saliency_model = AutoModelForImageSegmentation.from_pretrained(
            args.saliency_model_id,
            revision=args.saliency_model_revision,
            trust_remote_code=True,
        )
        saliency_model.to(saliency_device)
        saliency_model.eval()
        if saliency_device.type == "cuda":
            saliency_model.half()
        saliency_transform = transforms.Compose(
            [
                transforms.Resize((args.saliency_image_size, args.saliency_image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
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
            conf=args.primary_confidence,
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
        raw_primary_oracle_iou = _raw_mask_oracle(
            primary_masks,
            target,
            width,
            height,
        )
        raw_fallback_oracle_iou = _raw_mask_oracle(
            fallback_masks,
            target,
            width,
            height,
        )
        primary = select_mask(
            primary_masks,
            primary_confidences,
            args.primary_confidence,
            "largest",
        )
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
        raw_candidates: list[dict[str, Any]] = []
        if args.record_raw_candidates:
            raw_candidates.extend(
                _raw_candidate_rows(
                    "trained-yolo",
                    primary_masks,
                    primary_confidences,
                    fallback_masks,
                    fallback_confidences,
                    target,
                    width,
                    height,
                    proposal,
                )
            )
            raw_candidates.extend(
                _raw_candidate_rows(
                    "yoloe-refinement",
                    fallback_masks,
                    fallback_confidences,
                    primary_masks,
                    primary_confidences,
                    target,
                    width,
                    height,
                    proposal,
                )
            )
            if clip_model is not None:
                raw_masks = [*primary_masks, *fallback_masks]
                semantic_features = _clip_candidate_features(
                    frame,
                    raw_masks,
                    clip_model,
                    clip_processor,
                    clip_text_features,
                    clip_device,
                    args.clip_batch_size,
                )
                for candidate, semantic in zip(
                    raw_candidates,
                    semantic_features,
                    strict=True,
                ):
                    candidate.update(semantic)
            if saliency_model is not None:
                import torch
                import torch.nn.functional as functional
                from PIL import Image

                assert saliency_transform is not None
                assert saliency_device is not None
                rgb_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                saliency_tensor = saliency_transform(rgb_image).unsqueeze(0).to(saliency_device)
                if saliency_device.type == "cuda":
                    saliency_tensor = saliency_tensor.half()
                with torch.inference_mode():
                    saliency_prediction = saliency_model(saliency_tensor)[-1].sigmoid()
                    saliency_prediction = functional.interpolate(
                        saliency_prediction,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )
                saliency_probability = np.asarray(
                    saliency_prediction[0, 0].float().cpu().numpy(),
                    dtype=np.float32,
                )
                saliency_mask = largest_component(
                    np.where(
                        saliency_probability >= args.saliency_threshold,
                        255,
                        0,
                    ).astype(np.uint8)
                ).astype(bool)
                saliency_features = _candidate_saliency_features(
                    [*primary_masks, *fallback_masks],
                    saliency_probability,
                    saliency_mask,
                )
                for candidate, saliency in zip(
                    raw_candidates,
                    saliency_features,
                    strict=True,
                ):
                    candidate.update(saliency)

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
                "raw_primary_candidate_count": int(primary_masks.shape[0]),
                "raw_fallback_candidate_count": int(fallback_masks.shape[0]),
                "raw_primary_oracle_iou": raw_primary_oracle_iou,
                "raw_fallback_oracle_iou": raw_fallback_oracle_iou,
                "raw_source_oracle_iou": max(
                    raw_primary_oracle_iou,
                    raw_fallback_oracle_iou,
                ),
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
                "raw_candidates": raw_candidates,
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
        "primary_confidence": args.primary_confidence,
        "refinement_model": str(args.refinement_model.resolve()),
        "sam_model": None if args.skip_sam else str(args.sam_model.resolve()),
        "sam_skipped": args.skip_sam,
        "raw_candidates_recorded": args.record_raw_candidates,
        "clip_model_id": args.clip_model_id,
        "clip_model_revision": args.clip_model_revision if args.clip_model_id else None,
        "clip_prompts": list(CLIP_PROMPTS) if args.clip_model_id else None,
        "saliency_model_id": args.saliency_model_id,
        "saliency_model_revision": (
            args.saliency_model_revision if args.saliency_model_id else None
        ),
        "saliency_image_size": args.saliency_image_size if args.saliency_model_id else None,
        "saliency_threshold": args.saliency_threshold if args.saliency_model_id else None,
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
        "raw_primary_oracle": _summary([row["raw_primary_oracle_iou"] for row in rows]),
        "raw_fallback_oracle": _summary([row["raw_fallback_oracle_iou"] for row in rows]),
        "raw_source_oracle": _summary([row["raw_source_oracle_iou"] for row in rows]),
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
    print(f"Raw primary candidate oracle: {report['raw_primary_oracle']}")
    print(f"Raw fallback candidate oracle: {report['raw_fallback_oracle']}")
    print(f"Raw source candidate oracle: {report['raw_source_oracle']}")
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
