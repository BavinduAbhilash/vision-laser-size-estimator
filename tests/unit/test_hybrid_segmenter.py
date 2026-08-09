from __future__ import annotations

import cv2
import numpy as np

from size_estimator.domain.models import SegmentationResult, UInt8Image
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
