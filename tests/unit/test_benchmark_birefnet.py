from __future__ import annotations

import json
import runpy
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_birefnet.py"))
_candidate_mask = cast(Callable[..., np.ndarray], _SCRIPT["_candidate_mask"])
_mask_features = cast(Callable[..., dict[str, float]], _SCRIPT["_mask_features"])
_agreement_features = cast(
    Callable[..., dict[str, float]],
    _SCRIPT["_agreement_features"],
)
_deployed_iou = cast(Callable[..., float], _SCRIPT["_deployed_iou"])
_load_baseline = cast(Callable[..., dict[str, float] | None], _SCRIPT["_load_baseline"])
_selected_config = cast(Callable[..., Mapping[str, Any]], _SCRIPT["_selected_config"])


def test_candidate_mask_can_retain_only_the_largest_component() -> None:
    probability = np.zeros((20, 20), dtype=np.float32)
    probability[1:3, 1:3] = 0.9
    probability[8:16, 8:16] = 0.8

    mask = _candidate_mask(probability, 0.5, "largest-component")

    assert not mask[1, 1]
    assert mask[10, 10]
    assert int(mask.sum()) == 64


def test_mask_features_describe_a_confident_centered_object() -> None:
    probability = np.full((10, 10), 0.1, dtype=np.float32)
    probability[2:8, 2:8] = 0.9
    mask = probability >= 0.5

    features = _mask_features(probability, mask)

    assert features["area_fraction"] == 0.36
    assert features["center_x"] == 0.5
    assert features["center_y"] == 0.5
    assert features["center_distance"] == 0.0
    assert features["bbox_area_fraction"] == 0.36
    assert features["bbox_fill_fraction"] == 1.0
    assert features["edge_coverage"] == 0.0
    assert features["foreground_probability"] == pytest.approx(0.9)
    assert features["background_probability"] == pytest.approx(0.1)


def test_agreement_features_report_containment_and_expansion() -> None:
    current = np.zeros((10, 10), dtype=bool)
    current[3:7, 3:7] = True
    candidate = np.zeros((10, 10), dtype=bool)
    candidate[2:8, 2:8] = True

    features = _agreement_features(current, candidate)

    assert features["current_contained_by_candidate"] == 1.0
    assert features["candidate_contained_by_current"] == pytest.approx(16 / 36)
    assert features["candidate_current_area_ratio"] == pytest.approx(36 / 16)
    assert features["current_candidate_iou"] == pytest.approx(16 / 36)


def test_deployed_iou_reconstructs_the_frozen_sam_gate() -> None:
    gate = {
        "minimum_sam_confidence": 0.0,
        "minimum_proposal_sam_iou": 0.5,
        "minimum_sam_area_ratio": 0.85,
        "maximum_sam_area_ratio": 1.2,
    }
    accepted = {
        "sam_available": True,
        "sam_confidence": 0.9,
        "proposal_sam_iou": 0.8,
        "sam_area_ratio": 1.0,
        "sam_iou": 0.9,
        "proposal_iou": 0.4,
    }
    rejected = {**accepted, "sam_area_ratio": 1.5}

    assert _deployed_iou(accepted, gate) == 0.9
    assert _deployed_iou(rejected, gate) == 0.4


def test_selected_config_honors_a_frozen_choice() -> None:
    configs: Sequence[Mapping[str, Any]] = (
        {"threshold": 0.4, "mask_policy": "all", "mean_iou": 0.8},
        {"threshold": 0.5, "mask_policy": "largest-component", "mean_iou": 0.7},
    )

    selected = _selected_config(
        configs,
        threshold=0.5,
        mask_policy="largest-component",
    )

    assert selected["mean_iou"] == 0.7


def test_load_baseline_rejects_a_different_sample(tmp_path: Path) -> None:
    report_path = tmp_path / "baseline.json"
    report_path.write_text(
        json.dumps(
            {
                "split": "val",
                "sample_size": 1,
                "selection_seed": 2026,
                "deployed_gate": {},
                "images": [{"image": "different.jpg"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sampled image names do not match"):
        _load_baseline(
            report_path,
            split="val",
            sample_size=1,
            seed=2026,
            image_names=["expected.jpg"],
        )
