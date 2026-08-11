from __future__ import annotations

import numpy as np

from size_estimator.domain.interfaces import ObjectSegmenter
from size_estimator.domain.models import SegmentationResult, UInt8Image
from size_estimator.vision.candidate_selector import LinearCandidateSelector
from size_estimator.vision.mask_selection import mask_containment_and_expansion


class HybridSegmenter:
    """Replace weak primary masks only with compatible, more-complete fallback masks."""

    def __init__(
        self,
        primary: ObjectSegmenter,
        fallback: ObjectSegmenter,
        *,
        point_corrector: ObjectSegmenter | None = None,
        automatic_refiner: ObjectSegmenter | None = None,
        everyday_candidate: ObjectSegmenter | None = None,
        candidate_selector: LinearCandidateSelector | None = None,
        trigger_confidence: float = 0.25,
        trigger_quality: float = 0.25,
        minimum_mask_fraction: float = 0.03,
        minimum_accepted_quality: float = 0.25,
        minimum_primary_containment: float = 0.0,
        minimum_expansion: float = 1.15,
        maximum_expansion: float = 20.0,
        always_compare_fallback: bool = False,
        minimum_competing_confidence_advantage: float = 0.5,
        maximum_competing_quality_deficit: float = 0.1,
        maximum_competing_area_ratio: float = 3.0,
        minimum_refinement_agreement: float = 0.5,
        minimum_refinement_area_ratio: float = 0.85,
        maximum_refinement_area_ratio: float = 1.2,
    ) -> None:
        if not 0.0 <= minimum_primary_containment <= 1.0:
            raise ValueError("Minimum primary containment must be between zero and one")
        if minimum_expansion <= 0.0 or maximum_expansion < minimum_expansion:
            raise ValueError("Fallback expansion bounds are invalid")
        if not 0.0 <= minimum_competing_confidence_advantage <= 1.0:
            raise ValueError("Competing confidence advantage must be between zero and one")
        if not 0.0 <= maximum_competing_quality_deficit <= 1.0:
            raise ValueError("Competing quality deficit must be between zero and one")
        if maximum_competing_area_ratio <= 0.0:
            raise ValueError("Competing area ratio must be positive")
        if not 0.0 <= minimum_refinement_agreement <= 1.0:
            raise ValueError("Minimum refinement agreement must be between zero and one")
        if (
            minimum_refinement_area_ratio <= 0.0
            or maximum_refinement_area_ratio < minimum_refinement_area_ratio
        ):
            raise ValueError("Refinement area-ratio bounds are invalid")
        if (everyday_candidate is None) != (candidate_selector is None):
            raise ValueError(
                "Everyday candidate and candidate selector must be configured together"
            )
        self._primary = primary
        self._fallback = fallback
        self._point_corrector = point_corrector
        self._automatic_refiner = automatic_refiner
        self._everyday_candidate = everyday_candidate
        self._candidate_selector = candidate_selector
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
        self._always_compare_fallback = always_compare_fallback
        self._minimum_competing_confidence_advantage = minimum_competing_confidence_advantage
        self._maximum_competing_quality_deficit = maximum_competing_quality_deficit
        self._maximum_competing_area_ratio = maximum_competing_area_ratio
        self._minimum_refinement_agreement = minimum_refinement_agreement
        self._minimum_refinement_area_ratio = minimum_refinement_area_ratio
        self._maximum_refinement_area_ratio = maximum_refinement_area_ratio

    def load(self) -> None:
        self._primary.load()
        self._fallback.load()
        loaded = {id(self._primary), id(self._fallback)}
        for extra in (
            self._point_corrector,
            self._automatic_refiner,
            self._everyday_candidate,
        ):
            if extra is not None and id(extra) not in loaded:
                extra.load()
                loaded.add(id(extra))
        if self._candidate_selector is not None:
            self._candidate_selector.load()

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        primary = self._primary.segment(frame)
        needs_fallback = self._requires_fallback(primary)
        if not needs_fallback and not self._always_compare_fallback:
            return self._complete_proposal(
                primary,
                primary,
                None,
                "trained-yolo",
                frame,
            )

        self._release_cuda_cache()
        fallback = self._fallback.segment(frame)
        if not np.any(fallback.mask):
            return self._complete_proposal(
                primary,
                primary,
                fallback,
                "trained-yolo",
                frame,
            )
        if not np.any(primary.mask):
            return self._complete_proposal(
                self._fallback_result(
                    fallback,
                    "Primary model returned no mask; fallback accepted.",
                ),
                primary,
                fallback,
                "yoloe-refinement",
                frame,
            )

        containment_rejection: str | None = None
        if needs_fallback and fallback.quality_score >= primary.quality_score:
            accepted, relationship = self._compatible_expansion(primary, fallback)
            if accepted:
                return self._complete_proposal(
                    self._fallback_result(
                        fallback,
                        f"Primary quality gate triggered. Fallback accepted ({relationship}).",
                    ),
                    primary,
                    fallback,
                    "yoloe-refinement",
                    frame,
                )
            containment_rejection = f"Fallback rejected by containment gate ({relationship})."

        competing, relationship = self._is_compelling_competitor(primary, fallback)
        if self._always_compare_fallback and competing:
            return self._complete_proposal(
                self._fallback_result(
                    fallback,
                    "Full candidate comparison accepted a stronger open-world mask "
                    f"({relationship}).",
                ),
                primary,
                fallback,
                "yoloe-confidence-competitor",
                frame,
            )
        if containment_rejection is not None:
            primary = self._with_reason(primary, f"{containment_rejection} Kept primary mask.")
        return self._complete_proposal(
            primary,
            primary,
            fallback,
            "trained-yolo",
            frame,
        )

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

    def _is_compelling_competitor(
        self,
        primary: SegmentationResult,
        fallback: SegmentationResult,
    ) -> tuple[bool, str]:
        confidence_advantage = fallback.confidence - primary.confidence
        quality_deficit = primary.quality_score - fallback.quality_score
        _, area_ratio = mask_containment_and_expansion(primary.mask > 0, fallback.mask > 0)
        accepted = (
            confidence_advantage >= self._minimum_competing_confidence_advantage
            and quality_deficit <= self._maximum_competing_quality_deficit
            and area_ratio <= self._maximum_competing_area_ratio
        )
        relationship = (
            f"{confidence_advantage:+.2f} confidence advantage, "
            f"{quality_deficit:+.2f} quality deficit, {area_ratio:.2f}x area ratio"
        )
        return accepted, relationship

    @staticmethod
    def _fallback_result(fallback: SegmentationResult, prefix: str) -> SegmentationResult:
        reason = fallback.selection_reason or "Fallback supplied a complete-object mask."
        return SegmentationResult(
            mask=fallback.mask,
            confidence=fallback.confidence,
            class_id=fallback.class_id,
            class_name=fallback.class_name,
            model_source=fallback.model_source,
            quality_score=fallback.quality_score,
            selection_reason=f"{prefix} {reason}",
        )

    def _finalize(
        self,
        result: SegmentationResult,
        frame: UInt8Image,
    ) -> SegmentationResult:
        refined = self._refine_from_box(result, frame)
        return self._reject_if_weak(refined, frame)

    def _complete_proposal(
        self,
        proposal: SegmentationResult,
        primary: SegmentationResult,
        fallback: SegmentationResult | None,
        proposal_source: str,
        frame: UInt8Image,
    ) -> SegmentationResult:
        if self._everyday_candidate is not None and self._candidate_selector is not None:
            self._release_cuda_cache()
            candidate = self._everyday_candidate.segment(frame)
            decision = self._candidate_selector.select(
                primary,
                fallback,
                proposal,
                candidate,
                proposal_source,
            )
            proposal = decision.selected
        return self._finalize(proposal, frame)

    def _refine_from_box(
        self,
        proposal: SegmentationResult,
        frame: UInt8Image,
    ) -> SegmentationResult:
        refine_method = getattr(self._automatic_refiner, "segment_from_box", None)
        if not callable(refine_method) or not np.any(proposal.mask):
            return proposal
        rows, columns = np.nonzero(proposal.mask)
        bbox = (
            int(columns.min()),
            int(rows.min()),
            int(columns.max()),
            int(rows.max()),
        )
        self._release_cuda_cache()
        refinement: SegmentationResult = refine_method(frame, bbox)
        if not np.any(refinement.mask):
            return proposal
        proposal_mask = proposal.mask > 0
        refinement_mask = refinement.mask > 0
        intersection = int(np.count_nonzero(proposal_mask & refinement_mask))
        union = int(np.count_nonzero(proposal_mask | refinement_mask))
        proposal_pixels = int(np.count_nonzero(proposal_mask))
        agreement = intersection / union if union else 0.0
        area_ratio = int(np.count_nonzero(refinement_mask)) / proposal_pixels
        relationship = f"{agreement:.1%} agreement, {area_ratio:.2f}x area ratio"
        accepted = (
            agreement >= self._minimum_refinement_agreement
            and self._minimum_refinement_area_ratio
            <= area_ratio
            <= self._maximum_refinement_area_ratio
        )
        if not accepted:
            reason = proposal.selection_reason or "Automatic proposal retained."
            return self._with_reason(
                proposal,
                f"{reason} SAM2 box refinement rejected ({relationship}).",
            )
        reason = refinement.selection_reason or "SAM2 refined the automatic object box."
        return SegmentationResult(
            mask=refinement.mask,
            confidence=refinement.confidence,
            class_id=proposal.class_id,
            class_name=proposal.class_name,
            model_source=refinement.model_source,
            quality_score=refinement.quality_score,
            selection_reason=(
                f"SAM2 box refinement accepted ({relationship}) after "
                f"{proposal.model_source}. {reason}"
            ),
        )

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
