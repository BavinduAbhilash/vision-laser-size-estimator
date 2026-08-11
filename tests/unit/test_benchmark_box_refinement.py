from __future__ import annotations

import runpy
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np

from size_estimator.vision.mask_selection import SelectedMask

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_box_refinement.py"))
_build_parser = cast(Callable[[], Any], _SCRIPT["build_parser"])
_mask_bbox = cast(Callable[[np.ndarray, float], list[float] | None], _SCRIPT["_mask_bbox"])
_gate_summary = cast(Callable[..., dict[str, Any]], _SCRIPT["_gate_summary"])
_geometry_features = cast(
    Callable[[np.ndarray | None], dict[str, float]],
    _SCRIPT["_geometry_features"],
)
_raw_mask_oracle = cast(Callable[..., float], _SCRIPT["_raw_mask_oracle"])
_raw_candidate_rows = cast(Callable[..., list[dict[str, Any]]], _SCRIPT["_raw_candidate_rows"])
_candidate_clip_images = cast(Callable[..., list[Any]], _SCRIPT["_candidate_clip_images"])
_candidate_saliency_features = cast(
    Callable[..., list[dict[str, float]]],
    _SCRIPT["_candidate_saliency_features"],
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


def test_primary_confidence_is_configurable_for_checkpoint_comparisons() -> None:
    parser = _build_parser()

    assert parser.parse_args([]).primary_confidence == 0.15
    assert parser.parse_args(["--primary-confidence", "0.10"]).primary_confidence == 0.10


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


def test_raw_mask_oracle_finds_the_best_unselected_candidate() -> None:
    target = np.zeros((20, 20), dtype=bool)
    target[5:15, 5:15] = True
    wrong = np.zeros((20, 20), dtype=np.float32)
    wrong[0:3, 0:3] = 1.0
    correct = target.astype(np.float32)

    score = _raw_mask_oracle(np.stack((wrong, correct)), target, 20, 20)

    assert score == 1.0


def test_raw_candidate_rows_capture_cross_source_consensus_without_target_leakage() -> None:
    target = np.zeros((20, 20), dtype=bool)
    target[5:15, 5:15] = True
    wrong = np.zeros((20, 20), dtype=np.float32)
    wrong[0:3, 0:3] = 1.0
    correct = target.astype(np.float32)
    primary_masks = np.stack((wrong, correct))
    fallback_masks = np.stack((correct,))

    rows = _raw_candidate_rows(
        "trained-yolo",
        primary_masks,
        np.asarray([0.9, 0.8], dtype=np.float32),
        fallback_masks,
        np.asarray([0.7], dtype=np.float32),
        target,
        20,
        20,
        correct.astype(bool),
    )

    assert len(rows) == 2
    assert rows[0]["confidence_rank"] == 0.0
    assert rows[1]["target_iou"] == 1.0
    assert rows[1]["cross_source_iou"] == 1.0
    assert rows[1]["is_current_proposal"] is True


def test_candidate_clip_images_include_full_crop_and_isolated_views() -> None:
    frame = np.full((20, 30, 3), 240, dtype=np.uint8)
    frame[5:15, 10:20] = 20
    mask = np.zeros((20, 30), dtype=np.float32)
    mask[5:15, 10:20] = 1.0

    images = _candidate_clip_images(frame, [mask])

    assert len(images) == 3
    assert images[0].size == (30, 20)
    assert images[1].size == images[2].size
    assert np.asarray(images[2])[0, 0].tolist() == [127, 127, 127]


def test_candidate_saliency_features_measure_foreground_agreement() -> None:
    probability = np.full((20, 20), 0.1, dtype=np.float32)
    saliency = np.zeros((20, 20), dtype=bool)
    saliency[5:15, 5:15] = True
    probability[saliency] = 0.9
    matching = saliency.astype(np.float32)
    wrong = np.zeros((20, 20), dtype=np.float32)
    wrong[0:4, 0:4] = 1.0

    features = _candidate_saliency_features([matching, wrong], probability, saliency)

    assert features[0]["saliency_iou"] == 1.0
    assert features[0]["saliency_candidate_containment"] == 1.0
    assert features[0]["saliency_probability_contrast"] > 0.7
    assert features[1]["saliency_iou"] == 0.0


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
