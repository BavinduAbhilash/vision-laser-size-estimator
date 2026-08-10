from __future__ import annotations

import cv2
import numpy as np

from size_estimator.domain.models import SegmentationResult, UInt8Image
from size_estimator.vision.candidate_selector import (
    CandidateSelectorDecision,
    LinearCandidateSelector,
)
from size_estimator.vision.hybrid_segmenter import HybridSegmenter


class FakeSegmenter:
    def __init__(self, result: SegmentationResult) -> None:
        self.result = result
        self.loaded = False
        self.segment_calls = 0

    def load(self) -> None:
        self.loaded = True

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        assert self.loaded
        self.segment_calls += 1
        return self.result


class FakePointSegmenter(FakeSegmenter):
    def __init__(self, segment_result: SegmentationResult) -> None:
        super().__init__(segment_result)
        self.point: tuple[int, int] | None = None

    def segment_at_point(self, frame: UInt8Image, x: int, y: int) -> SegmentationResult:
        self.point = (x, y)
        return self.result


class FakeBoxSegmenter(FakeSegmenter):
    def __init__(self, segment_result: SegmentationResult) -> None:
        super().__init__(segment_result)
        self.bbox: tuple[int, int, int, int] | None = None

    def segment_from_box(
        self,
        frame: UInt8Image,
        bbox: tuple[int, int, int, int],
    ) -> SegmentationResult:
        self.bbox = bbox
        return self.result


class FakeCandidateSelector(LinearCandidateSelector):
    def __init__(self) -> None:
        self.loaded = False
        self.select_calls = 0

    def load(self) -> None:
        self.loaded = True

    def select(
        self,
        primary: SegmentationResult,
        fallback: SegmentationResult | None,
        current: SegmentationResult,
        candidate: SegmentationResult,
        proposal_source: str,
    ) -> CandidateSelectorDecision:
        assert self.loaded
        assert primary.model_source == "trained-yolo"
        assert fallback is None
        assert current.model_source == "trained-yolo"
        assert proposal_source == "trained-yolo"
        self.select_calls += 1
        return CandidateSelectorDecision(candidate, 0.12, 0.8, True)


def result(
    *,
    confidence: float,
    quality: float,
    source: str,
    rectangle: tuple[int, int, int, int],
) -> SegmentationResult:
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, rectangle[:2], rectangle[2:], 255, -1)
    return SegmentationResult(
        mask=mask,
        confidence=confidence,
        class_name="object",
        model_source=source,
        quality_score=quality,
    )


def test_hybrid_replaces_low_quality_fragment_with_fallback() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.16,
            quality=0.10,
            source="trained-yolo",
            rectangle=(45, 45, 52, 52),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.97,
            quality=0.88,
            source="sam2-zero-shot-fallback",
            rectangle=(20, 20, 80, 85),
        )
    )
    segmenter = HybridSegmenter(primary, fallback)
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert selected.model_source == "sam2-zero-shot-fallback"
    assert selected.quality_score == 0.88
    assert fallback.segment_calls == 1
    assert selected.selection_reason is not None
    assert "quality gate" in selected.selection_reason


def test_hybrid_skips_fallback_for_strong_primary_mask() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.91,
            quality=0.82,
            source="trained-yolo",
            rectangle=(20, 20, 80, 80),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.99,
            quality=0.90,
            source="sam2-zero-shot-fallback",
            rectangle=(10, 10, 90, 90),
        )
    )
    segmenter = HybridSegmenter(primary, fallback)
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert selected.model_source == "trained-yolo"
    assert fallback.segment_calls == 0


def test_everyday_candidate_is_loaded_and_selected_after_primary_proposal() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.91,
            quality=0.82,
            source="trained-yolo",
            rectangle=(20, 20, 80, 80),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.60,
            quality=0.70,
            source="yoloe-open-vocabulary-refinement",
            rectangle=(18, 18, 82, 82),
        )
    )
    candidate = FakeSegmenter(
        result(
            confidence=0.95,
            quality=0.90,
            source="coco-yolo26m-everyday-object",
            rectangle=(19, 19, 81, 81),
        )
    )
    selector = FakeCandidateSelector()
    segmenter = HybridSegmenter(
        primary,
        fallback,
        everyday_candidate=candidate,
        candidate_selector=selector,
    )
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert selected.model_source == "coco-yolo26m-everyday-object"
    assert fallback.segment_calls == 0
    assert candidate.loaded is True
    assert candidate.segment_calls == 1
    assert selector.select_calls == 1


def test_full_candidate_comparison_accepts_a_much_more_confident_fallback() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.30,
            quality=0.90,
            source="trained-yolo",
            rectangle=(10, 20, 50, 60),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.85,
            quality=0.82,
            source="yoloe-open-vocabulary-refinement",
            rectangle=(45, 20, 85, 60),
        )
    )
    segmenter = HybridSegmenter(primary, fallback, always_compare_fallback=True)
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert fallback.segment_calls == 1
    assert selected.model_source == "yoloe-open-vocabulary-refinement"
    assert selected.selection_reason is not None
    assert "Full candidate comparison accepted" in selected.selection_reason


def test_full_candidate_comparison_rejects_an_oversized_fallback() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.20,
            quality=0.90,
            source="trained-yolo",
            rectangle=(40, 40, 60, 60),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.90,
            quality=0.85,
            source="yoloe-open-vocabulary-refinement",
            rectangle=(10, 10, 90, 90),
        )
    )
    segmenter = HybridSegmenter(
        primary,
        fallback,
        always_compare_fallback=True,
        trigger_confidence=0.0,
        trigger_quality=0.0,
        minimum_mask_fraction=0.0,
    )
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert fallback.segment_calls == 1
    assert selected.model_source == "trained-yolo"


def test_hybrid_keeps_primary_when_fallback_quality_is_worse() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.30,
            quality=0.40,
            source="trained-yolo",
            rectangle=(15, 15, 75, 75),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.86,
            quality=0.20,
            source="sam2-zero-shot-fallback",
            rectangle=(1, 1, 98, 98),
        )
    )
    segmenter = HybridSegmenter(primary, fallback, trigger_confidence=0.35)
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert selected.model_source == "trained-yolo"
    assert fallback.segment_calls == 1


def test_hybrid_withholds_result_when_all_masks_are_below_quality_gate() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.15,
            quality=0.10,
            source="trained-yolo",
            rectangle=(45, 45, 52, 52),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.85,
            quality=0.20,
            source="sam2-zero-shot-fallback",
            rectangle=(1, 1, 98, 98),
        )
    )
    segmenter = HybridSegmenter(primary, fallback)
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert not np.any(selected.mask)
    assert selected.model_source == "quality-gate"
    assert selected.selection_reason is not None
    assert "withheld" in selected.selection_reason


def test_containment_gate_accepts_a_complete_expansion() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.16,
            quality=0.80,
            source="trained-yolo",
            rectangle=(30, 30, 60, 60),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.75,
            quality=0.90,
            source="yoloe-open-vocabulary-refinement",
            rectangle=(20, 20, 70, 70),
        )
    )
    segmenter = HybridSegmenter(primary, fallback, minimum_primary_containment=0.8)
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert selected.model_source == "yoloe-open-vocabulary-refinement"
    assert selected.selection_reason is not None
    assert "100.0% containment" in selected.selection_reason


def test_containment_gate_rejects_an_unrelated_fallback() -> None:
    primary = FakeSegmenter(
        result(
            confidence=0.16,
            quality=0.80,
            source="trained-yolo",
            rectangle=(15, 15, 45, 45),
        )
    )
    fallback = FakeSegmenter(
        result(
            confidence=0.75,
            quality=0.90,
            source="yoloe-open-vocabulary-refinement",
            rectangle=(55, 55, 95, 95),
        )
    )
    segmenter = HybridSegmenter(primary, fallback, minimum_primary_containment=0.8)
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert selected.model_source == "trained-yolo"
    assert selected.selection_reason is not None
    assert "rejected by containment gate" in selected.selection_reason


def test_separate_point_corrector_is_used_for_user_guidance() -> None:
    primary_result = result(
        confidence=0.90,
        quality=0.90,
        source="trained-yolo",
        rectangle=(20, 20, 80, 80),
    )
    point_result = result(
        confidence=0.98,
        quality=0.95,
        source="sam2-point-prompt",
        rectangle=(10, 10, 90, 90),
    )
    point_corrector = FakePointSegmenter(point_result)
    segmenter = HybridSegmenter(
        FakeSegmenter(primary_result),
        FakeSegmenter(primary_result),
        point_corrector=point_corrector,
    )
    segmenter.load()

    selected = segmenter.segment_at_point(np.zeros((100, 100, 3), dtype=np.uint8), 40, 60)

    assert segmenter.point_correction_available is True
    assert point_corrector.loaded is True
    assert point_corrector.point == (40, 60)
    assert selected.model_source == "sam2-point-prompt"


def test_agreeing_box_refinement_sharpens_a_strong_primary_mask() -> None:
    primary_result = result(
        confidence=0.90,
        quality=0.90,
        source="trained-yolo",
        rectangle=(20, 20, 80, 80),
    )
    refined_result = result(
        confidence=0.98,
        quality=0.95,
        source="sam2-box-refinement",
        rectangle=(22, 22, 78, 78),
    )
    refiner = FakeBoxSegmenter(refined_result)
    segmenter = HybridSegmenter(
        FakeSegmenter(primary_result),
        FakeSegmenter(primary_result),
        automatic_refiner=refiner,
    )
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert refiner.loaded is True
    assert refiner.bbox == (20, 20, 80, 80)
    assert selected.model_source == "sam2-box-refinement"
    assert selected.class_name == "object"
    assert selected.selection_reason is not None
    assert "box refinement accepted" in selected.selection_reason


def test_box_refinement_with_large_area_change_is_rejected() -> None:
    primary_result = result(
        confidence=0.90,
        quality=0.90,
        source="trained-yolo",
        rectangle=(20, 20, 80, 80),
    )
    refiner = FakeBoxSegmenter(
        result(
            confidence=0.98,
            quality=0.95,
            source="sam2-box-refinement",
            rectangle=(35, 35, 65, 65),
        )
    )
    segmenter = HybridSegmenter(
        FakeSegmenter(primary_result),
        FakeSegmenter(primary_result),
        automatic_refiner=refiner,
    )
    segmenter.load()

    selected = segmenter.segment(np.zeros((100, 100, 3), dtype=np.uint8))

    assert selected.model_source == "trained-yolo"
    assert selected.selection_reason is not None
    assert "box refinement rejected" in selected.selection_reason
