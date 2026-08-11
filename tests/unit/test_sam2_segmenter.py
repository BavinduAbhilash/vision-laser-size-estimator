from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from size_estimator.vision.sam2_segmenter import Sam2Segmenter


class FakeTensor:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.values


def test_cached_point_selection_handles_square_letterbox_coordinates() -> None:
    frame = np.zeros((400, 200, 3), dtype=np.uint8)
    masks = np.zeros((2, 400, 400), dtype=bool)
    masks[0, :, :] = True
    masks[1, 100:301, 50:151] = True
    segmenter = Sam2Segmenter(Path("unused.pt"))
    segmenter._cached_frame_signature = segmenter._frame_signature(frame)
    segmenter._cached_masks = masks
    segmenter._cached_confidences = np.asarray([0.99, 0.96], dtype=np.float32)

    selected = segmenter._select_cached_candidate(frame, 100, 200)

    assert selected is not None
    assert selected.index == 1
    assert selected.area_fraction < 0.2


def test_box_prompt_returns_a_refined_mask(monkeypatch: Any) -> None:
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    masks = np.zeros((1, 100, 120), dtype=np.float32)
    masks[0, 20:81, 30:91] = 1.0
    prediction = SimpleNamespace(
        masks=SimpleNamespace(data=FakeTensor(masks)),
        boxes=SimpleNamespace(conf=FakeTensor(np.asarray([0.97], dtype=np.float32))),
    )
    prompts: dict[str, Any] = {}

    def predict(_frame: np.ndarray, **kwargs: Any) -> tuple[Any, int]:
        prompts.update(kwargs)
        return prediction, 640

    segmenter = Sam2Segmenter(Path("unused.pt"))
    segmenter._model = object()
    monkeypatch.setattr(segmenter, "_predict_result", predict)

    selected = segmenter.segment_from_box(frame, (30, 20, 90, 80))

    assert prompts["bboxes"] == [[30.0, 20.0, 90.0, 80.0]]
    assert selected.model_source == "sam2-box-refinement"
    assert selected.confidence == pytest.approx(0.97)
    assert np.count_nonzero(selected.mask) == 61 * 61
