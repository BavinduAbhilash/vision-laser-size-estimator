from __future__ import annotations

import runpy
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np

from size_estimator.vision.mask_selection import SelectedMask

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_box_refinement.py"))
_mask_bbox = cast(Callable[[np.ndarray, float], list[float] | None], _SCRIPT["_mask_bbox"])
_gate_summary = cast(Callable[..., dict[str, Any]], _SCRIPT["_gate_summary"])
_geometry_features = cast(
    Callable[[np.ndarray | None], dict[str, float]],
    _SCRIPT["_geometry_features"],
)
_choose_proposal = cast(
    Callable[[SelectedMask | None, SelectedMask | None, int, int], tuple[np.ndarray | None, str]],
    _SCRIPT["_choose_proposal"],
)


def selected_mask(
    rectangle: tuple[int, int, int, int],
    *,
    confidence: float,
    quality: float,
) -> SelectedMask:
    mask = np.zeros((100, 100), dtype=bool)
    x1, y1, x2, y2 = rectangle
    mask[y1:y2, x1:x2] = True
    return SelectedMask(
        index=0,
        mask=mask,
        confidence=confidence,
        quality_score=quality,
        area_fraction=float(mask.mean()),
        selection_policy="salient",
    )


def test_mask_bbox_applies_fractional_padding_and_clamps_to_frame() -> None:
    mask = np.zeros((100, 200), dtype=bool)
    mask[2:81, 3:91] = True

    assert _mask_bbox(mask, 0.0) == [3.0, 2.0, 90.0, 80.0]
    assert _mask_bbox(mask, 0.1) == [0.0, 0.0, 99.0, 88.0]


def test_mask_bbox_returns_none_for_empty_mask() -> None:
    assert _mask_bbox(np.zeros((20, 30), dtype=bool), 0.05) is None


def test_geometry_features_describe_centered_compact_masks() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[25:75, 25:75] = True

    features = _geometry_features(mask)

    assert features["center_x"] == 0.5
    assert features["center_y"] == 0.5
    assert features["center_distance"] == 0.0
    assert features["bbox_area_fraction"] == 0.25
    assert features["bbox_fill_fraction"] == 1.0
    assert features["edge_coverage"] == 0.0


def test_high_confidence_competitor_can_replace_a_wrong_but_strong_primary() -> None:
    primary = selected_mask((10, 20, 50, 60), confidence=0.30, quality=0.90)
    fallback = selected_mask((45, 20, 85, 60), confidence=0.85, quality=0.82)

    proposal, source = _choose_proposal(primary, fallback, 100, 100)

    assert source == "yoloe-confidence-competitor"
    assert proposal is not None
    assert np.array_equal(proposal, fallback.mask)


def test_gate_summary_records_the_exact_deployed_decision() -> None:
    rows = [
        {
            "sam_available": True,
            "sam_confidence": 0.9,
            "proposal_sam_iou": 0.8,
            "sam_area_ratio": 1.05,
            "proposal_iou": 0.4,
            "sam_iou": 0.7,
        },
        {
            "sam_available": True,
            "sam_confidence": 0.95,
            "proposal_sam_iou": 0.4,
            "sam_area_ratio": 1.0,
            "proposal_iou": 0.6,
            "sam_iou": 0.8,
        },
    ]

    summary = _gate_summary(
        rows,
        minimum_confidence=0.0,
        minimum_agreement=0.5,
        minimum_area_ratio=0.85,
        maximum_area_ratio=1.2,
    )

    assert summary["refined_images"] == 1
    assert np.isclose(summary["mean_iou"], 0.65)
    assert summary["iou50_rate"] == 1.0
