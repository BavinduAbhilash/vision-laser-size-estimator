from __future__ import annotations

import runpy
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "fit_raw_candidate_ranker.py"))
_candidate_feature_row = cast(
    Callable[[Mapping[str, Any]], tuple[list[str], list[float]]],
    _SCRIPT["_candidate_feature_row"],
)
_normalized_descending_ranks = cast(
    Callable[[np.ndarray], np.ndarray],
    runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_box_refinement.py"))[
        "_normalized_descending_ranks"
    ],
)


def test_candidate_feature_row_excludes_ground_truth_iou() -> None:
    names, values = _candidate_feature_row(
        {
            "source": "yoloe-refinement",
            "confidence": 0.8,
            "target_iou": 0.99,
            "current_proposal_iou": 0.5,
        }
    )

    assert len(names) == len(values)
    assert "candidate_target_iou" not in names
    assert "candidate_current_proposal_iou" in names
    assert values[names.index("source_yoloe-refinement")] == 1.0


def test_normalized_rank_places_the_largest_value_first() -> None:
    ranks = _normalized_descending_ranks(np.asarray([0.2, 0.9, 0.5]))

    assert ranks.tolist() == [1.0, 0.0, 0.5]
