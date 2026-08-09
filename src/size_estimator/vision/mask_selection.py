from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

SelectionPolicy = Literal["largest", "confidence", "balanced", "salient"]
BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SelectedMask:
    index: int
    mask: BoolArray
    confidence: float
    quality_score: float
    area_fraction: float
    selection_policy: SelectionPolicy


def select_mask(
    masks: BoolArray | FloatArray,
    confidences: FloatArray,
    threshold: float,
    policy: SelectionPolicy,
) -> SelectedMask | None:
    """Select one likely foreground object without rewarding full-frame backgrounds."""
    if masks.ndim != 3 or masks.shape[0] != confidences.size:
        raise ValueError("Masks and confidences must describe the same candidates")
    eligible = np.flatnonzero(confidences >= threshold)
    if not eligible.size:
        return None

    binary_masks = masks if masks.dtype == np.bool_ else masks >= 0.5
    total_pixels = float(binary_masks.shape[1] * binary_masks.shape[2])
    areas = binary_masks.reshape(binary_masks.shape[0], -1).sum(axis=1).astype(np.float64)
    fractions = areas / total_pixels
    quality_scores = np.asarray(
        [mask_quality_score(binary_masks[index], float(confidences[index])) for index in eligible],
        dtype=np.float64,
    )

    if policy == "largest":
        local_index = int(np.argmax(areas[eligible]))
    elif policy == "confidence":
        local_index = int(np.argmax(confidences[eligible]))
    elif policy == "balanced":
        scores = confidences[eligible].astype(np.float64) * np.power(fractions[eligible], 0.25)
        local_index = int(np.argmax(scores))
    elif policy == "salient":
        salience_scores = quality_scores * confidences[eligible].astype(np.float64)
        local_index = int(np.argmax(salience_scores))
    else:
        raise ValueError(f"Unknown selection policy: {policy}")

    selected_index = int(eligible[local_index])
    return SelectedMask(
        index=selected_index,
        mask=binary_masks[selected_index],
        confidence=float(confidences[selected_index]),
        quality_score=float(quality_scores[local_index]),
        area_fraction=float(fractions[selected_index]),
        selection_policy=policy,
    )


def mask_quality_score(mask: BoolArray, _confidence: float) -> float:
    """Estimate geometric foreground plausibility independently from model confidence."""
    if mask.ndim != 2 or not mask.size:
        return 0.0
    area_fraction = float(np.count_nonzero(mask) / mask.size)
    if area_fraction <= 0.0:
        return 0.0

    # Tiny fragments are rarely the main object. Very large masks are often walls/floors.
    small_object_factor = min(1.0, (area_fraction / 0.06) ** 0.35)
    large_background_factor = (
        1.0 if area_fraction <= 0.68 else max(0.12, (1.0 - area_fraction) / (1.0 - 0.68))
    )

    top = float(mask[0, :].mean())
    bottom = float(mask[-1, :].mean())
    left = float(mask[:, 0].mean())
    right = float(mask[:, -1].mean())
    mean_edge_coverage = (top + bottom + left + right) / 4.0
    border_factor = max(0.25, 1.0 - 0.75 * mean_edge_coverage)
    if min(top, bottom, left, right) > 0.5:
        border_factor *= 0.35

    height, width = mask.shape
    center = mask[height * 3 // 8 : height * 5 // 8, width * 3 // 8 : width * 5 // 8]
    center_coverage = float(center.mean()) if center.size else 0.0
    center_factor = 0.88 + 0.12 * center_coverage

    score = small_object_factor * large_background_factor * border_factor * center_factor
    return float(max(0.0, min(1.0, score)))


def mask_containment_and_expansion(
    primary: BoolArray,
    fallback: BoolArray,
) -> tuple[float, float]:
    """Measure how completely a fallback contains and expands a primary mask."""
    if primary.ndim != 2 or fallback.ndim != 2 or primary.shape != fallback.shape:
        raise ValueError("Primary and fallback masks must have the same two-dimensional shape")
    primary_pixels = int(np.count_nonzero(primary))
    if not primary_pixels:
        return 1.0, float("inf")
    fallback_pixels = int(np.count_nonzero(fallback))
    intersection = int(np.count_nonzero(primary & fallback))
    return intersection / primary_pixels, fallback_pixels / primary_pixels
