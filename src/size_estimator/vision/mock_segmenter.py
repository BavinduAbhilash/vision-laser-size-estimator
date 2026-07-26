from __future__ import annotations

import numpy as np

from size_estimator.domain.models import SegmentationResult, UInt8Image
from size_estimator.vision.mask_processing import clean_binary_mask, largest_component


class MockSegmenter:
    """Segments the green synthetic object without any model dependency."""

    def __init__(self, supplied_mask: UInt8Image | None = None) -> None:
        self._supplied_mask = supplied_mask
        self._is_loaded = False

    def load(self) -> None:
        self._is_loaded = True

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        if not self._is_loaded:
            raise RuntimeError("Mock segmenter is not loaded")
        if self._supplied_mask is not None:
            mask = self._supplied_mask.copy()
        else:
            blue = frame[:, :, 0].astype(np.int16)
            green = frame[:, :, 1].astype(np.int16)
            red = frame[:, :, 2].astype(np.int16)
            selected = (green > 140) & (green > blue + 35) & (green > red + 35)
            mask = np.where(selected, 255, 0).astype(np.uint8)
        mask = largest_component(clean_binary_mask(mask, 3, 0, 1))
        return SegmentationResult(mask=mask, confidence=1.0, class_id=0, class_name="object")
