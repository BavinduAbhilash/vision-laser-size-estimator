from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from size_estimator.domain.models import SegmentationResult
from size_estimator.vision.mask_selection import mask_containment_and_expansion

BASELINE_FEATURES = (
    "primary_confidence",
    "primary_quality",
    "primary_area_fraction",
    "fallback_confidence",
    "fallback_quality",
    "fallback_area_fraction",
    "source_iou",
    "source_containment",
    "fallback_containment",
    "source_expansion",
    "primary_center_x",
    "primary_center_y",
    "primary_center_distance",
    "primary_bbox_area_fraction",
    "primary_bbox_fill_fraction",
    "primary_edge_coverage",
    "fallback_center_x",
    "fallback_center_y",
    "fallback_center_distance",
    "fallback_bbox_area_fraction",
    "fallback_bbox_fill_fraction",
    "fallback_edge_coverage",
)
CANDIDATE_FEATURES = (
    "area_fraction",
    "center_x",
    "center_y",
    "center_distance",
    "bbox_area_fraction",
    "bbox_fill_fraction",
    "edge_coverage",
    "foreground_probability",
    "background_probability",
    "uncertain_fraction",
    "current_candidate_iou",
    "current_contained_by_candidate",
    "candidate_contained_by_current",
    "candidate_current_area_ratio",
)
PROPOSAL_SOURCES = (
    "trained-yolo",
    "yoloe-refinement",
    "yoloe-confidence-competitor",
    "rejected",
)
COCO_CLASS_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


def _safe_ratio(numerator: float, denominator: float) -> float:
    return min(20.0, numerator / max(1e-6, denominator))


def candidate_selector_feature_row(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> tuple[list[str], list[float]]:
    names: list[str] = []
    values: list[float] = []

    def add(name: str, value: float) -> None:
        names.append(name)
        values.append(float(np.nan_to_num(value, nan=0.0, posinf=20.0, neginf=-20.0)))

    for key in BASELINE_FEATURES:
        add(f"baseline_{key}", float(baseline.get(key, 0.0)))
    candidate_features = candidate["candidate_features"]
    for key in CANDIDATE_FEATURES:
        add(f"candidate_{key}", float(candidate_features.get(key, 0.0)))
    add("candidate_probability_mean", float(candidate.get("probability_mean", 0.0)))
    add("candidate_probability_max", float(candidate.get("probability_max", 0.0)))
    candidate_class = candidate.get("candidate_class_name")
    for class_name in COCO_CLASS_NAMES:
        feature_name = class_name.replace(" ", "_")
        add(f"candidate_class_{feature_name}", float(candidate_class == class_name))
    add("candidate_class_unknown", float(candidate_class not in COCO_CLASS_NAMES))
    for source in PROPOSAL_SOURCES:
        add(f"proposal_source_{source}", float(baseline.get("proposal_source") == source))

    candidate_area = float(candidate_features.get("area_fraction", 0.0))
    candidate_bbox = float(candidate_features.get("bbox_area_fraction", 0.0))
    candidate_center = float(candidate_features.get("center_distance", 1.0))
    candidate_edge = float(candidate_features.get("edge_coverage", 0.0))
    for prefix in ("primary", "fallback"):
        baseline_area = float(baseline.get(f"{prefix}_area_fraction", 0.0))
        baseline_bbox = float(baseline.get(f"{prefix}_bbox_area_fraction", 0.0))
        baseline_center = float(baseline.get(f"{prefix}_center_distance", 1.0))
        baseline_edge = float(baseline.get(f"{prefix}_edge_coverage", 0.0))
        add(f"candidate_{prefix}_area_ratio", _safe_ratio(candidate_area, baseline_area))
        add(f"candidate_{prefix}_bbox_ratio", _safe_ratio(candidate_bbox, baseline_bbox))
        add(f"candidate_{prefix}_center_delta", candidate_center - baseline_center)
        add(f"candidate_{prefix}_edge_delta", candidate_edge - baseline_edge)
    add(
        "candidate_probability_margin",
        float(candidate_features.get("foreground_probability", 0.0))
        - float(candidate_features.get("background_probability", 0.0)),
    )
    return names, values


def _geometry_features(mask: np.ndarray) -> dict[str, float]:
    height, width = mask.shape
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return {
            "center_x": 0.5,
            "center_y": 0.5,
            "center_distance": 1.0,
            "bbox_area_fraction": 0.0,
            "bbox_fill_fraction": 0.0,
            "edge_coverage": 0.0,
        }
    center_x = float(columns.mean() / max(1, width - 1))
    center_y = float(rows.mean() / max(1, height - 1))
    bbox_pixels = int((columns.max() - columns.min() + 1) * (rows.max() - rows.min() + 1))
    return {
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
    }


def _binary_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.count_nonzero(first & second))
    union = int(np.count_nonzero(first | second))
    return intersection / union if union else 0.0


def _area_fraction(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask) / mask.size) if mask.size else 0.0


def runtime_feature_mappings(
    primary: SegmentationResult,
    fallback: SegmentationResult | None,
    current: SegmentationResult,
    candidate: SegmentationResult,
    proposal_source: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    primary_mask = primary.mask > 0
    fallback_mask = np.zeros_like(primary_mask) if fallback is None else fallback.mask > 0
    current_mask = current.mask > 0
    candidate_mask = candidate.mask > 0
    if np.any(primary_mask) and np.any(fallback_mask):
        source_iou = _binary_iou(primary_mask, fallback_mask)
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
    baseline: dict[str, Any] = {
        "primary_confidence": primary.confidence,
        "primary_quality": primary.quality_score,
        "primary_area_fraction": _area_fraction(primary_mask),
        "fallback_confidence": 0.0 if fallback is None else fallback.confidence,
        "fallback_quality": 0.0 if fallback is None else fallback.quality_score,
        "fallback_area_fraction": _area_fraction(fallback_mask),
        "source_iou": source_iou,
        "source_containment": source_containment,
        "fallback_containment": fallback_containment,
        "source_expansion": source_expansion,
        "proposal_source": proposal_source,
        **{f"primary_{key}": value for key, value in _geometry_features(primary_mask).items()},
        **{f"fallback_{key}": value for key, value in _geometry_features(fallback_mask).items()},
    }
    if np.any(current_mask) and np.any(candidate_mask):
        current_containment, candidate_area_ratio = mask_containment_and_expansion(
            current_mask,
            candidate_mask,
        )
        candidate_containment, _ = mask_containment_and_expansion(
            candidate_mask,
            current_mask,
        )
        agreement = _binary_iou(current_mask, candidate_mask)
    else:
        current_containment = 0.0
        candidate_area_ratio = 0.0
        candidate_containment = 0.0
        agreement = 0.0
    candidate_features = {
        "area_fraction": _area_fraction(candidate_mask),
        **_geometry_features(candidate_mask),
        "foreground_probability": candidate.confidence,
        "background_probability": 1.0 - candidate.confidence,
        "uncertain_fraction": 0.0,
        "current_candidate_iou": agreement,
        "current_contained_by_candidate": current_containment,
        "candidate_contained_by_current": candidate_containment,
        "candidate_current_area_ratio": candidate_area_ratio,
    }
    candidate_mapping: dict[str, Any] = {
        "candidate_class_name": candidate.class_name,
        "probability_mean": candidate.confidence,
        "probability_max": candidate.confidence,
        "candidate_features": candidate_features,
    }
    return candidate_mapping, baseline


@dataclass(frozen=True, slots=True)
class CandidateSelectorDecision:
    selected: SegmentationResult
    predicted_iou_delta: float
    candidate_agreement: float
    candidate_accepted: bool


class LinearCandidateSelector:
    """Apply a portable StandardScaler+Ridge candidate gate without scikit-learn."""

    def __init__(self, artifact_path: Path) -> None:
        self._artifact_path = artifact_path
        self._feature_names: list[str] = []
        self._mean = np.empty((0,), dtype=np.float64)
        self._scale = np.empty((0,), dtype=np.float64)
        self._coefficients = np.empty((0,), dtype=np.float64)
        self._intercept = 0.0
        self._decision_threshold = 0.0
        self._minimum_candidate_agreement = 0.0
        self._loaded = False

    def load(self) -> None:
        artifact = json.loads(self._artifact_path.read_text(encoding="utf-8"))
        if artifact.get("schema_version") != 1:
            raise ValueError("Unsupported candidate-selector schema")
        feature_names = artifact.get("feature_names")
        if not isinstance(feature_names, list) or not all(
            isinstance(name, str) for name in feature_names
        ):
            raise ValueError("Candidate-selector feature names are invalid")
        self._feature_names = feature_names
        self._mean = np.asarray(artifact.get("scaler_mean"), dtype=np.float64)
        self._scale = np.asarray(artifact.get("scaler_scale"), dtype=np.float64)
        self._coefficients = np.asarray(artifact.get("ridge_coefficients"), dtype=np.float64)
        expected_shape = (len(feature_names),)
        if (
            self._mean.shape != expected_shape
            or self._scale.shape != expected_shape
            or self._coefficients.shape != expected_shape
            or not np.all(np.isfinite(self._mean))
            or not np.all(np.isfinite(self._scale))
            or not np.all(np.isfinite(self._coefficients))
            or np.any(self._scale <= 0.0)
        ):
            raise ValueError("Candidate-selector linear parameters are invalid")
        self._intercept = float(artifact.get("ridge_intercept"))
        self._decision_threshold = float(artifact.get("decision_threshold"))
        self._minimum_candidate_agreement = float(artifact.get("minimum_candidate_agreement"))
        if not np.isfinite(self._intercept) or not np.isfinite(self._decision_threshold):
            raise ValueError("Candidate-selector scalar parameters are invalid")
        if not 0.0 <= self._minimum_candidate_agreement <= 1.0:
            raise ValueError("Candidate-selector agreement is outside [0, 1]")
        self._loaded = True

    @property
    def artifact_path(self) -> Path:
        return self._artifact_path

    def select(
        self,
        primary: SegmentationResult,
        fallback: SegmentationResult | None,
        current: SegmentationResult,
        candidate: SegmentationResult,
        proposal_source: str,
    ) -> CandidateSelectorDecision:
        if not self._loaded:
            raise RuntimeError("Candidate selector is not loaded")
        if not np.any(candidate.mask):
            return CandidateSelectorDecision(current, 0.0, 0.0, False)
        candidate_mapping, baseline = runtime_feature_mappings(
            primary,
            fallback,
            current,
            candidate,
            proposal_source,
        )
        names, values = candidate_selector_feature_row(candidate_mapping, baseline)
        if names != self._feature_names:
            raise ValueError("Candidate-selector runtime feature schema differs from its artifact")
        feature_array = np.asarray(values, dtype=np.float64)
        standardized = (feature_array - self._mean) / self._scale
        predicted_delta = float(standardized @ self._coefficients + self._intercept)
        agreement = float(candidate_mapping["candidate_features"]["current_candidate_iou"])
        accepted = (
            predicted_delta > self._decision_threshold
            and agreement >= self._minimum_candidate_agreement
        )
        relationship = f"predicted IoU gain {predicted_delta:+.3f}, {agreement:.1%} mask agreement"
        if accepted:
            selected = self._with_reason(
                candidate,
                f"Everyday-object candidate accepted ({relationship}).",
            )
            return CandidateSelectorDecision(selected, predicted_delta, agreement, True)
        selected = self._with_reason(
            current,
            f"Everyday-object candidate rejected ({relationship}).",
        )
        return CandidateSelectorDecision(selected, predicted_delta, agreement, False)

    @staticmethod
    def _with_reason(result: SegmentationResult, reason: str) -> SegmentationResult:
        previous = result.selection_reason
        return SegmentationResult(
            mask=result.mask,
            confidence=result.confidence,
            class_id=result.class_id,
            class_name=result.class_name,
            model_source=result.model_source,
            quality_score=result.quality_score,
            selection_reason=f"{reason} {previous}" if previous else reason,
        )
