from __future__ import annotations

import numpy as np

from size_estimator.domain.interfaces import ObjectSegmenter
from size_estimator.domain.models import SegmentationResult, UInt8Image


class HybridSegmenter:
    """Use trained YOLO first and replace low-quality fragments with a SAM2 mask."""

    def __init__(
        self,
        primary: ObjectSegmenter,
        fallback: ObjectSegmenter,
        *,
        trigger_confidence: float = 0.25,
        trigger_quality: float = 0.25,
        minimum_mask_fraction: float = 0.03,
        minimum_accepted_quality: float = 0.25,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._trigger_confidence = trigger_confidence
        self._trigger_quality = trigger_quality
        self._minimum_mask_fraction = minimum_mask_fraction
        self._minimum_accepted_quality = minimum_accepted_quality

    def load(self) -> None:
        self._primary.load()
        self._fallback.load()

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        primary = self._primary.segment(frame)
        if not self._requires_fallback(primary):
            return primary

        self._release_cuda_cache()
        fallback = self._fallback.segment(frame)
        if not np.any(fallback.mask):
            return self._reject_if_weak(primary, frame)
        if not np.any(primary.mask) or fallback.quality_score >= primary.quality_score:
            reason = fallback.selection_reason or "SAM2 supplied a stronger complete-object mask."
            selected = SegmentationResult(
                mask=fallback.mask,
                confidence=fallback.confidence,
                class_id=fallback.class_id,
                class_name=fallback.class_name,
                model_source=fallback.model_source,
                quality_score=fallback.quality_score,
                selection_reason=f"YOLO quality gate triggered. {reason}",
            )
            return self._reject_if_weak(selected, frame)
        return self._reject_if_weak(primary, frame)

    def segment_at_point(self, frame: UInt8Image, x: int, y: int) -> SegmentationResult:
        prompt_method = getattr(self._fallback, "segment_at_point", None)
        if not callable(prompt_method):
            raise RuntimeError("The configured fallback does not support point correction")
        self._release_cuda_cache()
        result: SegmentationResult = prompt_method(frame, x, y)
        return result

    def _requires_fallback(self, result: SegmentationResult) -> bool:
        if not np.any(result.mask):
            return True
        mask_fraction = float(np.count_nonzero(result.mask) / result.mask.size)
        return (
            result.confidence < self._trigger_confidence
            or result.quality_score < self._trigger_quality
            or mask_fraction < self._minimum_mask_fraction
        )

    def _reject_if_weak(self, result: SegmentationResult, frame: UInt8Image) -> SegmentationResult:
        if result.quality_score >= self._minimum_accepted_quality:
            return result
        return SegmentationResult(
            mask=np.zeros(frame.shape[:2], dtype=np.uint8),
            confidence=result.confidence,
            class_id=result.class_id,
            class_name=result.class_name,
            model_source="quality-gate",
            quality_score=result.quality_score,
            selection_reason=(
                "All available masks were below the minimum accepted quality; "
                "measurement was withheld."
            ),
        )

    @staticmethod
    def _release_cuda_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            return
