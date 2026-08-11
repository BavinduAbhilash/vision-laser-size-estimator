from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from size_estimator.domain.models import SegmentationResult
from size_estimator.vision.candidate_selector import (
    LinearCandidateSelector,
    candidate_selector_feature_row,
    runtime_feature_mappings,
)


def result(
    rectangle: tuple[int, int, int, int],
    *,
    confidence: float,
    source: str,
    class_name: str | None = None,
) -> SegmentationResult:
    mask = np.zeros((20, 20), dtype=np.uint8)
    x1, y1, x2, y2 = rectangle
    mask[y1:y2, x1:x2] = 255
    return SegmentationResult(
        mask=mask,
        confidence=confidence,
        class_name=class_name,
        model_source=source,
        quality_score=0.8,
    )


def write_selector(
    path: Path,
    feature_names: list[str],
    *,
    weighted_feature: str,
) -> None:
    coefficients = [0.0] * len(feature_names)
    coefficients[feature_names.index(weighted_feature)] = 1.0
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "feature_names": feature_names,
                "scaler_mean": [0.0] * len(feature_names),
                "scaler_scale": [1.0] * len(feature_names),
                "ridge_coefficients": coefficients,
                "ridge_intercept": 0.0,
                "decision_threshold": 0.5,
                "minimum_candidate_agreement": 0.55,
            }
        ),
        encoding="utf-8",
    )


def test_linear_selector_accepts_a_confident_agreeing_everyday_mask(tmp_path: Path) -> None:
    primary = result((4, 4, 16, 16), confidence=0.6, source="trained-yolo")
    fallback = result((5, 5, 15, 15), confidence=0.4, source="yoloe")
    candidate = result(
        (4, 4, 16, 16),
        confidence=0.9,
        source="coco-yolo26m-everyday-object",
        class_name="bottle",
    )
    candidate_mapping, baseline = runtime_feature_mappings(
        primary,
        fallback,
        primary,
        candidate,
        "trained-yolo",
    )
    feature_names, _ = candidate_selector_feature_row(candidate_mapping, baseline)
    artifact = tmp_path / "selector.json"
    write_selector(
        artifact,
        feature_names,
        weighted_feature="candidate_foreground_probability",
    )
    selector = LinearCandidateSelector(artifact)
    selector.load()

    decision = selector.select(
        primary,
        fallback,
        primary,
        candidate,
        "trained-yolo",
    )

    assert decision.candidate_accepted is True
    assert decision.selected.model_source == "coco-yolo26m-everyday-object"
    assert decision.predicted_iou_delta == 0.9
    assert decision.candidate_agreement == 1.0


def test_linear_selector_rejects_a_semantically_strong_but_disagreeing_mask(
    tmp_path: Path,
) -> None:
    primary = result((2, 2, 8, 8), confidence=0.6, source="trained-yolo")
    candidate = result(
        (12, 12, 18, 18),
        confidence=0.95,
        source="coco-yolo26m-everyday-object",
        class_name="cup",
    )
    candidate_mapping, baseline = runtime_feature_mappings(
        primary,
        None,
        primary,
        candidate,
        "trained-yolo",
    )
    feature_names, _ = candidate_selector_feature_row(candidate_mapping, baseline)
    artifact = tmp_path / "selector.json"
    write_selector(
        artifact,
        feature_names,
        weighted_feature="candidate_foreground_probability",
    )
    selector = LinearCandidateSelector(artifact)
    selector.load()

    decision = selector.select(primary, None, primary, candidate, "trained-yolo")

    assert decision.candidate_accepted is False
    assert decision.selected.model_source == "trained-yolo"
    assert decision.candidate_agreement == 0.0


def test_linear_selector_does_not_bypass_agreement_when_current_mask_is_empty(
    tmp_path: Path,
) -> None:
    current = result((0, 0, 0, 0), confidence=0.0, source="trained-yolo")
    candidate = result(
        (4, 4, 16, 16),
        confidence=0.95,
        source="coco-yolo26m-everyday-object",
        class_name="bottle",
    )
    candidate_mapping, baseline = runtime_feature_mappings(
        current,
        None,
        current,
        candidate,
        "trained-yolo",
    )
    feature_names, _ = candidate_selector_feature_row(candidate_mapping, baseline)
    artifact = tmp_path / "selector.json"
    write_selector(
        artifact,
        feature_names,
        weighted_feature="candidate_foreground_probability",
    )
    selector = LinearCandidateSelector(artifact)
    selector.load()

    decision = selector.select(current, None, current, candidate, "trained-yolo")

    assert decision.candidate_accepted is False
    assert not np.any(decision.selected.mask)
    assert decision.candidate_agreement == 0.0
