from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from size_estimator.vision.yolo_segmenter import YoloSegmenter


class EmptyYoloModel:
    def __init__(self) -> None:
        self.options: dict[str, Any] = {}

    def predict(self, **options: Any) -> list[Any]:
        self.options = options
        result = type("Result", (), {"masks": None, "boxes": None})()
        return [result]


def test_yolo26_candidate_uses_the_benchmarked_inference_head() -> None:
    model = EmptyYoloModel()
    segmenter = YoloSegmenter(
        Path("candidate.pt"),
        0.025,
        "0",
        selection_policy="largest",
        end_to_end=False,
        retina_masks=True,
        max_detections=100,
    )
    segmenter._model = model

    result = segmenter.segment(np.zeros((20, 30, 3), dtype=np.uint8))

    assert not np.any(result.mask)
    assert model.options["end2end"] is False
    assert model.options["retina_masks"] is True
    assert model.options["max_det"] == 100
