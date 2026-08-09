from __future__ import annotations

import numpy as np

from size_estimator.domain.interfaces import ObjectSegmenter
from size_estimator.domain.models import SegmentationResult, UInt8Image
from size_estimator.vision.mask_selection import mask_containment_and_expansion


class HybridSegmenter:
    """Replace weak primary masks only with compatible, more-complete fallback masks."""

    def __init__(
        self,
        primary: ObjectSegmenter,
        fallback: ObjectSegmenter,
        *,
        point_corrector: ObjectSegmenter | None = None,
        trigger_confidence: float = 0.25,
        trigger_quality: float = 0.25,
        minimum_mask_fraction: float = 0.03,
        minimum_accepted_quality: float = 0.25,
        minimum_primary_containment: float = 0.0,
        minimum_expansion: float = 1.15,
        maximum_expansion: float = 20.0,
    ) -> None:
        if not 0.0 <= minimum_primary_containment <= 1.0:
            raise ValueError("Minimum primary containment must be between zero and one")
        if minimum_expansion <= 0.0 or maximum_expansion < minimum_expansion:
            raise ValueError("Fallback expansion bounds are invalid")
        self._primary = primary
        self._fallback = fallback
        self._point_corrector = point_corrector
        if self._point_corrector is None and callable(
            getattr(self._fallback, "segment_at_point", None)
        ):
            self._point_corrector = self._fallback
        self._trigger_confidence = trigger_confidence
        self._trigger_quality = trigger_quality
        self._minimum_mask_fraction = minimum_mask_fraction
        self._minimum_accepted_quality = minimum_accepted_quality
        self._minimum_primary_containment = minimum_primary_containment
        self._minimum_expansion = minimum_expansion
        self._maximum_expansion = maximum_expansion

    def load(self) -> None:
        self._primary.load()
        self._fallback.load()
        if self._point_corrector is not None and self._point_corrector is not self._fallback:
            self._point_corrector.load()

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        primary = self._primary.segment(frame)
        if not self._requires_fallback(primary):
            return primary

        self._release_cuda_cache()
        fallback = self._fallback.segment(frame)
        if not np.any(fallback.mask):
            return self._reject_if_weak(primary, frame)
        if not np.any(primary.mask) or fallback.quality_score >= primary.quality_score:
            accepted, relationship = self._compatible_expansion(primary, fallback)
            if not accepted:
                return self._reject_if_weak(
                    self._with_reason(
                        primary,
                        "Fallback rejected by containment gate "
                        f"({relationship}); kept primary mask.",
                    ),
                    frame,
                )
            reason = (
                fallback.selection_reason or "Fallback supplied a stronger complete-object mask."
            )
            selected = SegmentationResult(
                mask=fallback.mask,
                confidence=fallback.confidence,
                class_id=fallback.class_id,
                class_name=fallback.class_name,
                model_source=fallback.model_source,
                quality_score=fallback.quality_score,
                selection_reason=(
                    f"Primary quality gate triggered. Fallback accepted ({relationship}). {reason}"
                ),
            )
            return self._reject_if_weak(selected, frame)
        return self._reject_if_weak(primary, frame)

    def segment_at_point(self, frame: UInt8Image, x: int, y: int) -> SegmentationResult:
        prompt_method = getattr(self._point_corrector, "segment_at_point", None)
        if not callable(prompt_method):
            raise RuntimeError("The configured fallback does not support point correction")
        self._release_cuda_cache()
        result: SegmentationResult = prompt_method(frame, x, y)
        return result

    @property
    def point_correction_available(self) -> bool:
        return callable(getattr(self._point_corrector, "segment_at_point", None))

    def _requires_fallback(self, result: SegmentationResult) -> bool:
        if not np.any(result.mask):
            return True
        mask_fraction = float(np.count_nonzero(result.mask) / result.mask.size)
        return (
            result.confidence < self._trigger_confidence
            or result.quality_score < self._trigger_quality
            or mask_fraction < self._minimum_mask_fraction
        )

    def _compatible_expansion(
        self,
        primary: SegmentationResult,
        fallback: SegmentationResult,
    ) -> tuple[bool, str]:
        if not np.any(primary.mask) or self._minimum_primary_containment <= 0.0:
            return True, "no containment restriction"
        containment, expansion = mask_containment_and_expansion(
            primary.mask > 0,
            fallback.mask > 0,
        )
        accepted = (
            containment >= self._minimum_primary_containment
            and self._minimum_expansion <= expansion <= self._maximum_expansion
        )
        relationship = f"{containment:.1%} containment, {expansion:.2f}x expansion"
        return accepted, relationship

    @staticmethod
    def _with_reason(result: SegmentationResult, reason: str) -> SegmentationResult:
        return SegmentationResult(
            mask=result.mask,
            confidence=result.confidence,
            class_id=result.class_id,
            class_name=result.class_name,
            model_source=result.model_source,
            quality_score=result.quality_score,
            selection_reason=reason,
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
