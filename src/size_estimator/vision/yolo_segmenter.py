from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from size_estimator.domain.models import SegmentationResult, UInt8Image
from size_estimator.vision.segmenter import resize_binary_mask


class YoloSegmenter:
    def __init__(self, model_path: Path, confidence_threshold: float, device: str = "cpu") -> None:
        self._model_path = model_path
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._model: Any | None = None

    def load(self) -> None:
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"YOLO weights not found: {self._model_path}. "
                "Provide local segmentation weights; automatic downloads are disabled."
            )
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Install the YOLO backend with 'uv sync --extra yolo'.") from error
        self._model = YOLO(str(self._model_path))

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        if self._model is None:
            raise RuntimeError("YOLO segmenter is not loaded")
        results = self._model.predict(
            source=frame,
            conf=self._confidence_threshold,
            device=self._device,
            verbose=False,
        )
        if not results or results[0].masks is None:
            return SegmentationResult(
                mask=np.zeros(frame.shape[:2], dtype=np.uint8),
                confidence=0.0,
            )

        result = results[0]
        masks = result.masks.data.cpu().numpy()
        areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
        primary_index = int(np.argmax(areas))
        raw_mask = np.where(masks[primary_index] >= 0.5, 255, 0).astype(np.uint8)
        mask = resize_binary_mask(raw_mask, frame.shape[1], frame.shape[0])

        confidence = float(result.boxes.conf[primary_index].item())
        class_id = int(result.boxes.cls[primary_index].item())
        names = result.names
        class_name = (
            str(names.get(class_id, class_id)) if isinstance(names, dict) else str(class_id)
        )
        return SegmentationResult(
            mask=mask,
            confidence=confidence,
            class_id=class_id,
            class_name=class_name,
        )
