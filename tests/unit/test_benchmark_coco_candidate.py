from __future__ import annotations

import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_coco_candidate.py"))
_candidate_features = cast(Callable[..., dict[str, float]], _SCRIPT["_candidate_features"])
_agreement_features = cast(Callable[..., dict[str, float]], _SCRIPT["_agreement_features"])


def test_candidate_features_capture_mask_geometry_and_model_confidence() -> None:
    mask = np.zeros((10, 20), dtype=bool)
    mask[2:8, 5:15] = True

    features = _candidate_features(mask, 0.8)

    assert features["area_fraction"] == 0.3
    assert features["foreground_probability"] == 0.8
    assert features["background_probability"] == pytest.approx(0.2)
    assert features["bbox_fill_fraction"] == 1.0
    assert features["edge_coverage"] == 0.0


def test_agreement_features_distinguish_containment_from_reverse_containment() -> None:
    current = np.zeros((10, 10), dtype=bool)
    current[3:7, 3:7] = True
    candidate = np.zeros((10, 10), dtype=bool)
    candidate[2:8, 2:8] = True

    features = _agreement_features(current, candidate)

    assert features["current_contained_by_candidate"] == 1.0
    assert features["candidate_contained_by_current"] == 16 / 36
    assert features["current_candidate_iou"] == 16 / 36
    assert features["candidate_current_area_ratio"] == 36 / 16
