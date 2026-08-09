from __future__ import annotations

from pathlib import Path

import numpy as np

from size_estimator.vision.sam2_segmenter import Sam2Segmenter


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
