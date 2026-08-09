from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from size_estimator.domain.models import SegmentationResult, UInt8Image
from size_estimator.vision.mask_selection import SelectedMask, SelectionPolicy, select_mask
from size_estimator.vision.segmenter import resize_binary_mask


class Sam2Segmenter:
    """Zero-shot foreground fallback using SAM2's predicted-mask quality scores."""

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.8,
        device: str = "cpu",
        *,
        image_sizes: tuple[int, ...] = (1024, 768, 640),
        selection_policy: SelectionPolicy = "salient",
    ) -> None:
        if not image_sizes or any(size <= 0 for size in image_sizes):
            raise ValueError("SAM2 image sizes must be positive")
        self._model_path = model_path
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._image_sizes = image_sizes
        self._selection_policy = selection_policy
        self._model: Any | None = None
        self._cached_frame_signature: tuple[int, int, int] | None = None
        self._cached_masks: NDArray[np.bool_] | None = None
        self._cached_confidences: NDArray[np.float32] | None = None

    def load(self) -> None:
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"SAM2 fallback weights not found: {self._model_path}. "
                "Automatic model downloads are disabled."
            )
        try:
            from ultralytics import SAM
        except ImportError as error:
            raise RuntimeError(
                "Install the YOLO dependencies with 'uv sync --extra yolo'."
            ) from error
        self._model = SAM(str(self._model_path))

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        if self._model is None:
            raise RuntimeError("SAM2 segmenter is not loaded")

        result, image_size_used = self._predict_result(frame)

        if result is None or result.masks is None or result.boxes is None:
            return self._empty_result(frame, "SAM2 did not generate a foreground candidate.")
        masks = np.asarray(result.masks.data.cpu().numpy(), dtype=np.float32)
        confidences = np.asarray(result.boxes.conf.cpu().numpy(), dtype=np.float32)
        self._cached_frame_signature = self._frame_signature(frame)
        self._cached_masks = masks >= 0.5
        self._cached_confidences = confidences
        selected = select_mask(
            masks,
            confidences,
            self._confidence_threshold,
            self._selection_policy,
        )
        if selected is None:
            return self._empty_result(frame, "No SAM2 mask passed the quality threshold.")

        raw_mask = np.where(selected.mask, 255, 0).astype(np.uint8)
        mask = resize_binary_mask(raw_mask, frame.shape[1], frame.shape[0])
        return SegmentationResult(
            mask=mask,
            confidence=selected.confidence,
            class_name="main object",
            model_source="sam2-zero-shot-fallback",
            quality_score=selected.quality_score,
            selection_reason=(
                f"SAM2 {selected.selection_policy} selection at {image_size_used}px; "
                f"mask covers {selected.area_fraction:.1%} of the image."
            ),
        )

    def segment_at_point(self, frame: UInt8Image, x: int, y: int) -> SegmentationResult:
        """Correct an ambiguous automatic mask with one foreground click."""
        if self._model is None:
            raise RuntimeError("SAM2 segmenter is not loaded")
        height, width = frame.shape[:2]
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError("Point prompt lies outside the image")

        cached = self._select_cached_candidate(frame, x, y)
        if cached is None:
            automatic_result, _ = self._predict_result(frame)
            if (
                automatic_result is not None
                and automatic_result.masks is not None
                and automatic_result.boxes is not None
            ):
                automatic_masks = np.asarray(
                    automatic_result.masks.data.cpu().numpy(), dtype=np.float32
                )
                automatic_confidences = np.asarray(
                    automatic_result.boxes.conf.cpu().numpy(), dtype=np.float32
                )
                cached = self._select_candidate_at_point(
                    automatic_masks >= 0.5,
                    automatic_confidences,
                    frame,
                    x,
                    y,
                )
        if cached is not None:
            raw_mask = np.where(cached.mask, 255, 0).astype(np.uint8)
            return SegmentationResult(
                mask=resize_binary_mask(raw_mask, width, height),
                confidence=cached.confidence,
                class_name="selected object",
                model_source="sam2-point-selection",
                quality_score=cached.quality_score,
                selection_reason=(
                    "User click selected the strongest complete SAM2 candidate containing "
                    f"({x}, {y}); mask covers {cached.area_fraction:.1%} of the image."
                ),
            )

        result, image_size_used = self._predict_result(
            frame,
            points=[[float(x), float(y)]],
            labels=[1],
        )
        if result is None or result.masks is None or result.boxes is None:
            return self._empty_result(frame, "SAM2 could not segment the clicked object.")
        masks = np.asarray(result.masks.data.cpu().numpy(), dtype=np.float32)
        confidences = np.asarray(result.boxes.conf.cpu().numpy(), dtype=np.float32)
        selected = select_mask(masks, confidences, 0.0, "confidence")
        if selected is None:
            return self._empty_result(frame, "SAM2 could not segment the clicked object.")
        raw_mask = np.where(selected.mask, 255, 0).astype(np.uint8)
        return SegmentationResult(
            mask=resize_binary_mask(raw_mask, width, height),
            confidence=selected.confidence,
            class_name="selected object",
            model_source="sam2-point-prompt",
            quality_score=selected.quality_score,
            selection_reason=(
                f"User-guided SAM2 point at ({x}, {y}) using {image_size_used}px inference."
            ),
        )

    def segment_from_box(
        self,
        frame: UInt8Image,
        bbox: tuple[int, int, int, int],
    ) -> SegmentationResult:
        """Refine an automatic proposal using its bounding box as a SAM2 prompt."""
        if self._model is None:
            raise RuntimeError("SAM2 segmenter is not loaded")
        height, width = frame.shape[:2]
        x_min, y_min, x_max, y_max = bbox
        if not (0 <= x_min <= x_max < width and 0 <= y_min <= y_max < height):
            raise ValueError("Box prompt lies outside the image")
        result, image_size_used = self._predict_result(
            frame,
            bboxes=[[float(x_min), float(y_min), float(x_max), float(y_max)]],
        )
        if result is None or result.masks is None or result.boxes is None:
            return self._empty_result(frame, "SAM2 could not refine the proposed object box.")
        masks = np.asarray(result.masks.data.cpu().numpy(), dtype=np.float32)
        confidences = np.asarray(result.boxes.conf.cpu().numpy(), dtype=np.float32)
        selected = select_mask(masks, confidences, 0.0, "confidence")
        if selected is None:
            return self._empty_result(frame, "SAM2 could not refine the proposed object box.")
        raw_mask = np.where(selected.mask, 255, 0).astype(np.uint8)
        return SegmentationResult(
            mask=resize_binary_mask(raw_mask, width, height),
            confidence=selected.confidence,
            class_name="main object",
            model_source="sam2-box-refinement",
            quality_score=selected.quality_score,
            selection_reason=(
                f"SAM2 refined the automatic bounding box at {image_size_used}px; "
                f"mask covers {selected.area_fraction:.1%} of the image."
            ),
        )

    def _select_cached_candidate(self, frame: UInt8Image, x: int, y: int) -> SelectedMask | None:
        if (
            self._cached_frame_signature != self._frame_signature(frame)
            or self._cached_masks is None
            or self._cached_confidences is None
            or not self._cached_masks.size
        ):
            return None
        return self._select_candidate_at_point(
            self._cached_masks,
            self._cached_confidences,
            frame,
            x,
            y,
        )

    def _select_candidate_at_point(
        self,
        masks: NDArray[np.bool_],
        confidences: NDArray[np.float32],
        frame: UInt8Image,
        x: int,
        y: int,
    ) -> SelectedMask | None:
        if not masks.size:
            return None
        mask_height, mask_width = masks.shape[1:]
        frame_height, frame_width = frame.shape[:2]
        scale = min(mask_width / frame_width, mask_height / frame_height)
        resized_width, resized_height = frame_width * scale, frame_height * scale
        candidate_points = {
            (
                round(x / max(1, frame_width - 1) * (mask_width - 1)),
                round(y / max(1, frame_height - 1) * (mask_height - 1)),
            ),
            (round(x * scale), round(y * scale)),
            (
                round(x * scale + (mask_width - resized_width) / 2),
                round(y * scale + (mask_height - resized_height) / 2),
            ),
        }
        radius_x = max(1, round(mask_width * 0.03))
        radius_y = max(1, round(mask_height * 0.03))
        contains_point = np.zeros(masks.shape[0], dtype=bool)
        for mask_x, mask_y in candidate_points:
            mask_x = min(mask_width - 1, max(0, mask_x))
            mask_y = min(mask_height - 1, max(0, mask_y))
            x_start = max(0, mask_x - radius_x)
            x_stop = min(mask_width, mask_x + radius_x + 1)
            y_start = max(0, mask_y - radius_y)
            y_stop = min(mask_height, mask_y + radius_y + 1)
            contains_point |= masks[:, y_start:y_stop, x_start:x_stop].any(axis=(1, 2))
        filtered_confidences = confidences.copy()
        filtered_confidences[~contains_point] = -1.0
        return select_mask(
            masks,
            filtered_confidences,
            self._confidence_threshold,
            "salient",
        )

    @staticmethod
    def _frame_signature(frame: UInt8Image) -> tuple[int, int, int]:
        height, width = frame.shape[:2]
        stride = max(1, min(height, width) // 48)
        sample = np.ascontiguousarray(frame[::stride, ::stride])
        return height, width, zlib.crc32(sample.tobytes())

    def _predict_result(
        self,
        frame: UInt8Image,
        *,
        bboxes: list[list[float]] | None = None,
        points: list[list[float]] | None = None,
        labels: list[int] | None = None,
    ) -> tuple[Any | None, int]:
        if self._model is None:
            raise RuntimeError("SAM2 segmenter is not loaded")
        model = self._model
        result: Any | None = None
        image_size_used = self._image_sizes[-1]
        for index, image_size in enumerate(self._image_sizes):
            try:
                prediction_batch: Any = model.predict(
                    source=frame,
                    bboxes=bboxes,
                    points=points,
                    labels=labels,
                    conf=0.25,
                    device=self._device,
                    imgsz=image_size,
                    verbose=False,
                    max_det=100,
                )
                result = prediction_batch[0] if prediction_batch else None
                image_size_used = image_size
                break
            except RuntimeError as error:
                if "out of memory" not in str(error).lower() or index == len(self._image_sizes) - 1:
                    raise
                self._release_cuda_cache()
        return result, image_size_used

    @staticmethod
    def _release_cuda_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            return

    @staticmethod
    def _empty_result(frame: UInt8Image, reason: str) -> SegmentationResult:
        return SegmentationResult(
            mask=np.zeros(frame.shape[:2], dtype=np.uint8),
            confidence=0.0,
            class_name="main object",
            model_source="sam2-zero-shot-fallback",
            selection_reason=reason,
        )
