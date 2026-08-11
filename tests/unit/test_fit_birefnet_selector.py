from __future__ import annotations

import runpy
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "fit_birefnet_selector.py"))
_feature_row = cast(
    Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[list[str], list[float]]],
    _SCRIPT["_feature_row"],
)
_best_threshold = cast(Callable[..., tuple[float, dict[str, float]]], _SCRIPT["_best_threshold"])


def candidate_row() -> dict[str, Any]:
    return {
        "candidate_class_name": "bottle",
        "probability_mean": 0.4,
        "probability_max": 0.99,
        "candidate_features": {
            "area_fraction": 0.3,
            "center_x": 0.5,
            "center_y": 0.5,
            "center_distance": 0.0,
            "bbox_area_fraction": 0.4,
            "bbox_fill_fraction": 0.75,
            "edge_coverage": 0.0,
            "foreground_probability": 0.9,
            "background_probability": 0.1,
            "uncertain_fraction": 0.02,
        },
        "candidate_iou": 0.95,
    }


def baseline_row() -> dict[str, Any]:
    return {
        "primary_area_fraction": 0.2,
        "fallback_area_fraction": 0.25,
        "primary_bbox_area_fraction": 0.3,
        "fallback_bbox_area_fraction": 0.35,
        "primary_center_distance": 0.1,
        "fallback_center_distance": 0.2,
        "primary_edge_coverage": 0.0,
        "fallback_edge_coverage": 0.1,
        "proposal_source": "trained-yolo",
        "proposal_iou": 0.1,
        "primary_iou": 0.99,
        "fallback_iou": 0.98,
    }


def test_feature_row_contains_observable_values_but_no_iou_targets() -> None:
    names, values = _feature_row(candidate_row(), baseline_row())

    assert len(names) == len(values)
    assert "candidate_primary_area_ratio" in names
    assert "candidate_probability_margin" in names
    assert values[names.index("candidate_class_bottle")] == 1.0
    assert values[names.index("candidate_class_person")] == 0.0
    assert values[names.index("candidate_class_unknown")] == 0.0
    assert "proposal_source_trained-yolo" in names
    assert "baseline_source_iou" in names
    assert "baseline_primary_iou" not in names
    assert "baseline_fallback_iou" not in names
    assert "baseline_proposal_iou" not in names


def test_best_threshold_can_recover_complementary_candidate_masks() -> None:
    predictions = np.asarray([-0.5, 0.5, -0.2, 0.8])
    current = np.asarray([0.9, 0.1, 0.8, 0.2])
    candidate = np.asarray([0.1, 0.9, 0.2, 0.8])

    _, selected = _best_threshold(predictions, current, candidate)

    assert selected["mean_iou"] == pytest.approx(0.85)
    assert selected["iou50_rate"] == 1.0
    assert selected["candidate_rate"] == 0.5
