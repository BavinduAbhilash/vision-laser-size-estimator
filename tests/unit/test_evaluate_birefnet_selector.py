from __future__ import annotations

import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np


def test_evaluator_loads_without_refitting_a_model() -> None:
    namespace = runpy.run_path(
        str(Path(__file__).parents[2] / "scripts" / "evaluate_birefnet_selector.py")
    )

    assert "evaluate" in namespace
    assert "fit" not in namespace


def test_candidate_choice_requires_predicted_gain_and_mask_agreement() -> None:
    namespace = runpy.run_path(
        str(Path(__file__).parents[2] / "scripts" / "evaluate_birefnet_selector.py")
    )
    choose = cast(Callable[..., tuple[np.ndarray, np.ndarray]], namespace["_candidate_choices"])
    predictions = np.asarray([0.2, -0.1, 0.3])
    features = np.asarray([[0.7], [0.9], [0.4]])

    choices, agreements = choose(
        predictions,
        features,
        ["candidate_current_candidate_iou"],
        decision_threshold=0.0,
        minimum_candidate_agreement=0.55,
    )

    assert choices.tolist() == [True, False, False]
    assert agreements.tolist() == [0.7, 0.9, 0.4]
