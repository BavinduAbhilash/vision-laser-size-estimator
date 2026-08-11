from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from size_estimator.domain.models import SegmentationResult, UInt8Image
from size_estimator.vision.mask_selection import SelectionPolicy, select_mask
from size_estimator.vision.segmenter import resize_binary_mask


class YoloSegmenter:
    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float,
        device: str = "cpu",
        *,
        image_size: int = 640,
        selection_policy: SelectionPolicy = "largest",
        model_source: str = "trained-yolo",
        end_to_end: bool | None = None,
        retina_masks: bool = False,
        max_detections: int = 100,
    ) -> None:
        if max_detections <= 0:
            raise ValueError("Maximum detections must be positive")
        self._model_path = model_path
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._image_size = image_size
        self._selection_policy = selection_policy
        self._model_source = model_source
        self._end_to_end = end_to_end
        self._retina_masks = retina_masks
        self._max_detections = max_detections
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
        prediction_options: dict[str, Any] = {
            "source": frame,
            "conf": self._confidence_threshold,
            "device": self._device,
            "imgsz": self._image_size,
            "verbose": False,
            "retina_masks": self._retina_masks,
            "max_det": self._max_detections,
        }
        if self._end_to_end is not None:
            prediction_options["end2end"] = self._end_to_end
        results = self._model.predict(
            **prediction_options,
        )
        if not results or results[0].masks is None or results[0].boxes is None:
            return SegmentationResult(
                mask=np.zeros(frame.shape[:2], dtype=np.uint8),
                confidence=0.0,
                model_source=self._model_source,
                selection_reason="No YOLO mask passed the confidence threshold.",
            )

        result = results[0]
        masks = np.asarray(result.masks.data.cpu().numpy(), dtype=np.float32)
        confidences = np.asarray(result.boxes.conf.cpu().numpy(), dtype=np.float32)
        selected = select_mask(
            masks,
            confidences,
            self._confidence_threshold,
            self._selection_policy,
        )
        if selected is None:
            return SegmentationResult(
                mask=np.zeros(frame.shape[:2], dtype=np.uint8),
                confidence=0.0,
                model_source=self._model_source,
                selection_reason="No YOLO mask passed the confidence threshold.",
            )
        primary_index = selected.index
        raw_mask = np.where(selected.mask, 255, 0).astype(np.uint8)
        mask = resize_binary_mask(raw_mask, frame.shape[1], frame.shape[0])

        class_id = int(result.boxes.cls[primary_index].item())
        names = result.names
        class_name = (
            str(names.get(class_id, class_id)) if isinstance(names, dict) else str(class_id)
        )
        return SegmentationResult(
            mask=mask,
            confidence=selected.confidence,
            class_id=class_id,
            class_name=class_name,
            model_source=self._model_source,
            quality_score=selected.quality_score,
            selection_reason=f"Selected by {selected.selection_policy} mask policy.",
        )
