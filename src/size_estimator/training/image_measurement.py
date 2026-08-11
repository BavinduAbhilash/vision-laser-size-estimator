from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import cv2
import numpy as np

from size_estimator.calibration.calibration_loader import load_calibration
from size_estimator.config import MaskConfig, QuadtreeConfig
from size_estimator.domain.interfaces import ObjectSegmenter
from size_estimator.domain.models import CameraIntrinsics, UInt8Image
from size_estimator.geometry.projection import physical_cell_size_to_pixels
from size_estimator.pipeline.mask_measurement import measure_segmented_mask
from size_estimator.training.openimages import largest_yolo_polygon
from size_estimator.vision.candidate_selector import LinearCandidateSelector
from size_estimator.vision.hybrid_segmenter import HybridSegmenter
from size_estimator.vision.mask_processing import clean_binary_mask, largest_component
from size_estimator.vision.sam2_segmenter import Sam2Segmenter
from size_estimator.vision.yolo_segmenter import YoloSegmenter
from size_estimator.visualization.overlay import draw_measurement_overlay

MIN_DISTANCE_M = 0.01
MAX_DISTANCE_M = 10.0
MIN_CELL_SIZE_MM = 0.1
MAX_CELL_SIZE_MM = 1000.0
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 30_000_000


class ImageMeasurementError(ValueError):
    """A safe error that can be returned to the local dashboard client."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class _StoredSegmentation:
    filename: str
    frame: UInt8Image
    mask: UInt8Image
    confidence: float
    class_id: int | None
    class_name: str | None
    model_source: str
    quality_score: float
    selection_reason: str | None
    quality_rejected: bool
    intrinsics: CameraIntrinsics


class ImageMeasurementService:
    """Cache uploaded masks so distance changes do not rerun model inference."""

    def __init__(
        self,
        model_path: Path = Path("models/yolo-seg.pt"),
        calibration_path: Path = Path("configs/calibration.example.yaml"),
        *,
        device: str = "0",
        confidence_threshold: float = 0.15,
        refinement_model_path: Path = Path("models/yoloe-26s-seg-pf.pt"),
        refinement_confidence_threshold: float = 0.05,
        everyday_candidate_enabled: bool = True,
        everyday_model_path: Path = Path("models/yolo26m-seg.pt"),
        everyday_selector_path: Path = Path("models/everyday-object-selector.json"),
        everyday_confidence_threshold: float = 0.025,
        minimum_primary_containment: float = 0.8,
        always_compare_refinement: bool = True,
        minimum_competing_confidence_advantage: float = 0.5,
        maximum_competing_quality_deficit: float = 0.1,
        maximum_competing_area_ratio: float = 3.0,
        fallback_model_path: Path = Path("models/sam2.1_t.pt"),
        fallback_confidence_threshold: float = 0.8,
        box_refinement_enabled: bool = True,
        minimum_box_refinement_agreement: float = 0.5,
        minimum_box_refinement_area_ratio: float = 0.85,
        maximum_box_refinement_area_ratio: float = 1.2,
        minimum_accepted_quality: float = 0.25,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
        feedback_directory: Path = Path("data/feedback"),
        segmenter: ObjectSegmenter | None = None,
        intrinsics: CameraIntrinsics | None = None,
        mask_config: MaskConfig | None = None,
        grid_config: QuadtreeConfig | None = None,
        cache_size: int = 6,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between zero and one")
        if not 0.0 <= fallback_confidence_threshold <= 1.0:
            raise ValueError("fallback_confidence_threshold must be between zero and one")
        if not 0.0 <= refinement_confidence_threshold <= 1.0:
            raise ValueError("refinement_confidence_threshold must be between zero and one")
        if not 0.0 <= everyday_confidence_threshold <= 1.0:
            raise ValueError("everyday_confidence_threshold must be between zero and one")
        if not 0.0 <= minimum_primary_containment <= 1.0:
            raise ValueError("minimum_primary_containment must be between zero and one")
        if not 0.0 <= minimum_competing_confidence_advantage <= 1.0:
            raise ValueError("minimum_competing_confidence_advantage must be between zero and one")
        if not 0.0 <= maximum_competing_quality_deficit <= 1.0:
            raise ValueError("maximum_competing_quality_deficit must be between zero and one")
        if maximum_competing_area_ratio <= 0.0:
            raise ValueError("maximum_competing_area_ratio must be positive")
        if not 0.0 <= minimum_box_refinement_agreement <= 1.0:
            raise ValueError("minimum_box_refinement_agreement must be between zero and one")
        if (
            minimum_box_refinement_area_ratio <= 0.0
            or maximum_box_refinement_area_ratio < minimum_box_refinement_area_ratio
        ):
            raise ValueError("box-refinement area-ratio bounds are invalid")
        if not 0.0 <= minimum_accepted_quality <= 1.0:
            raise ValueError("minimum_accepted_quality must be between zero and one")
        if max_upload_bytes <= 0 or max_image_pixels <= 0 or cache_size <= 0:
            raise ValueError("Upload and cache limits must be positive")
        self.model_path = model_path
        self.calibration_path = calibration_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.refinement_model_path = refinement_model_path
        self.refinement_confidence_threshold = refinement_confidence_threshold
        self.everyday_candidate_enabled = everyday_candidate_enabled
        self.everyday_model_path = everyday_model_path
        self.everyday_selector_path = everyday_selector_path
        self.everyday_confidence_threshold = everyday_confidence_threshold
        self.minimum_primary_containment = minimum_primary_containment
        self.always_compare_refinement = always_compare_refinement
        self.minimum_competing_confidence_advantage = minimum_competing_confidence_advantage
        self.maximum_competing_quality_deficit = maximum_competing_quality_deficit
        self.maximum_competing_area_ratio = maximum_competing_area_ratio
        self.fallback_model_path = fallback_model_path
        self.fallback_confidence_threshold = fallback_confidence_threshold
        self.box_refinement_enabled = box_refinement_enabled
        self.minimum_box_refinement_agreement = minimum_box_refinement_agreement
        self.minimum_box_refinement_area_ratio = minimum_box_refinement_area_ratio
        self.maximum_box_refinement_area_ratio = maximum_box_refinement_area_ratio
        self.minimum_accepted_quality = minimum_accepted_quality
        self.max_upload_bytes = max_upload_bytes
        self.max_image_pixels = max_image_pixels
        self.feedback_directory = feedback_directory.resolve()
        self._base_intrinsics = intrinsics or load_calibration(calibration_path)
        self._segmenter: ObjectSegmenter
        if segmenter is None:
            primary: ObjectSegmenter = YoloSegmenter(
                model_path,
                confidence_threshold,
                device,
                image_size=640,
                selection_policy="largest",
            )
            point_corrector = (
                Sam2Segmenter(
                    fallback_model_path,
                    fallback_confidence_threshold,
                    device,
                    selection_policy="salient",
                )
                if fallback_model_path.is_file()
                else None
            )
            if refinement_model_path.is_file():
                everyday_available = (
                    everyday_candidate_enabled
                    and everyday_model_path.is_file()
                    and everyday_selector_path.is_file()
                )
                self._segmenter = HybridSegmenter(
                    primary,
                    YoloSegmenter(
                        refinement_model_path,
                        refinement_confidence_threshold,
                        device,
                        image_size=640,
                        selection_policy="salient",
                        model_source="yoloe-open-vocabulary-refinement",
                    ),
                    point_corrector=point_corrector,
                    automatic_refiner=(point_corrector if box_refinement_enabled else None),
                    everyday_candidate=(
                        YoloSegmenter(
                            everyday_model_path,
                            everyday_confidence_threshold,
                            device,
                            image_size=640,
                            selection_policy="largest",
                            model_source="coco-yolo26m-everyday-object",
                            end_to_end=False,
                            retina_masks=True,
                        )
                        if everyday_available
                        else None
                    ),
                    candidate_selector=(
                        LinearCandidateSelector(everyday_selector_path)
                        if everyday_available
                        else None
                    ),
                    minimum_accepted_quality=0.0,
                    minimum_primary_containment=minimum_primary_containment,
                    always_compare_fallback=always_compare_refinement,
                    minimum_competing_confidence_advantage=(minimum_competing_confidence_advantage),
                    maximum_competing_quality_deficit=maximum_competing_quality_deficit,
                    maximum_competing_area_ratio=maximum_competing_area_ratio,
                    minimum_refinement_agreement=minimum_box_refinement_agreement,
                    minimum_refinement_area_ratio=minimum_box_refinement_area_ratio,
                    maximum_refinement_area_ratio=maximum_box_refinement_area_ratio,
                )
            elif point_corrector is not None:
                self._segmenter = HybridSegmenter(
                    primary,
                    point_corrector,
                    automatic_refiner=(point_corrector if box_refinement_enabled else None),
                    minimum_accepted_quality=0.0,
                    minimum_refinement_agreement=minimum_box_refinement_agreement,
                    minimum_refinement_area_ratio=minimum_box_refinement_area_ratio,
                    maximum_refinement_area_ratio=maximum_box_refinement_area_ratio,
                )
            else:
                self._segmenter = primary
        else:
            self._segmenter = segmenter
        self._provided_segmenter = segmenter is not None
        self._mask_config = mask_config or MaskConfig()
        self._grid_config = (grid_config or QuadtreeConfig()).model_copy(update={"mode": "grid"})
        self._cache_size = cache_size
        self._model_loaded = False
        self._model_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._feedback_lock = threading.Lock()
        self._images: OrderedDict[str, _StoredSegmentation] = OrderedDict()
        self._renders: OrderedDict[str, bytes] = OrderedDict()

    def describe(self) -> dict[str, Any]:
        model_available = self._provided_segmenter or self.model_path.is_file()
        calibration = self._base_intrinsics
        everyday_candidate_available = (
            self.everyday_candidate_enabled
            and self.everyday_model_path.is_file()
            and self.everyday_selector_path.is_file()
        )
        box_refinement_available = (
            self.box_refinement_enabled and self.fallback_model_path.is_file()
        )
        if everyday_candidate_available:
            proposal_message = "Three-source everyday-object masking is ready"
        else:
            proposal_message = "Trained YOLO and YOLOE dual-proposal comparison are ready"
        if box_refinement_available:
            proposal_message += (
                " with automatic SAM2 box refinement and separate SAM2 click correction."
            )
        else:
            proposal_message += " with separate SAM2 click correction."
        return {
            "ready": model_available,
            "model": str(self.model_path),
            "refinement_model": str(self.refinement_model_path),
            "refinement_available": self.refinement_model_path.is_file(),
            "everyday_candidate_enabled": self.everyday_candidate_enabled,
            "everyday_model": str(self.everyday_model_path),
            "everyday_selector": str(self.everyday_selector_path),
            "everyday_candidate_available": everyday_candidate_available,
            "minimum_primary_containment": self.minimum_primary_containment,
            "always_compare_refinement": self.always_compare_refinement,
            "minimum_competing_confidence_advantage": (self.minimum_competing_confidence_advantage),
            "maximum_competing_quality_deficit": self.maximum_competing_quality_deficit,
            "maximum_competing_area_ratio": self.maximum_competing_area_ratio,
            "fallback_model": str(self.fallback_model_path),
            "fallback_available": self.fallback_model_path.is_file(),
            "box_refinement_enabled": self.box_refinement_enabled,
            "box_refinement_available": box_refinement_available,
            "minimum_box_refinement_agreement": self.minimum_box_refinement_agreement,
            "box_refinement_area_ratio": [
                self.minimum_box_refinement_area_ratio,
                self.maximum_box_refinement_area_ratio,
            ],
            "point_correction_available": self._point_correction_available(),
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "min_distance_m": MIN_DISTANCE_M,
            "max_distance_m": MAX_DISTANCE_M,
            "default_cell_size_mm": self._grid_config.target_cell_size_mm,
            "min_cell_size_mm": MIN_CELL_SIZE_MM,
            "max_cell_size_mm": MAX_CELL_SIZE_MM,
            "max_upload_bytes": self.max_upload_bytes,
            "feedback_directory": str(self.feedback_directory),
            "feedback_count": self._feedback_count(),
            "calibration": {
                "path": str(self.calibration_path),
                "image_width": calibration.image_width,
                "image_height": calibration.image_height,
                "fx": calibration.fx,
                "fy": calibration.fy,
            },
            "message": (
                (
                    proposal_message
                    if self.refinement_model_path.is_file() and self.fallback_model_path.is_file()
                    else (
                        "Trained YOLO is ready; one or more optional refinement models "
                        "are unavailable."
                    )
                )
                if model_available
                else f"Trained model not found: {self.model_path}"
            ),
        }

    def analyze(
        self,
        image_bytes: bytes,
        filename: str,
        distance_m: float,
        cell_size_mm: float,
    ) -> dict[str, Any]:
        self._validate_controls(distance_m, cell_size_mm)
        frame = self._decode_image(image_bytes)
        height, width = frame.shape[:2]
        intrinsics = self._base_intrinsics.scaled_to(width, height)
        undistorted = cast(
            UInt8Image,
            cv2.undistort(frame, intrinsics.camera_matrix, intrinsics.distortion_array),
        )
        with self._model_lock:
            if not self._model_loaded:
                if not self._provided_segmenter and not self.model_path.is_file():
                    raise ImageMeasurementError(
                        f"Trained model not found: {self.model_path}", status_code=503
                    )
                self._segmenter.load()
                self._model_loaded = True
            raw_segmentation = self._segmenter.segment(undistorted)

        mask = clean_binary_mask(
            raw_segmentation.mask,
            self._mask_config.morphology_kernel_size,
            self._mask_config.opening_iterations,
            self._mask_config.closing_iterations,
        )
        mask = largest_component(mask)
        quality_rejected = (
            raw_segmentation.model_source != "unknown"
            and raw_segmentation.quality_score < self.minimum_accepted_quality
        )
        image_id = uuid4().hex
        stored = _StoredSegmentation(
            filename=self._safe_filename(filename),
            frame=undistorted,
            mask=mask,
            confidence=raw_segmentation.confidence,
            class_id=raw_segmentation.class_id,
            class_name=raw_segmentation.class_name,
            model_source=raw_segmentation.model_source,
            quality_score=raw_segmentation.quality_score,
            selection_reason=raw_segmentation.selection_reason,
            quality_rejected=quality_rejected,
            intrinsics=intrinsics,
        )
        with self._cache_lock:
            self._images[image_id] = stored
            self._trim_cache(self._images, self._cache_size)
        return self._render(image_id, stored, distance_m, cell_size_mm, inference_reused=False)

    def remeasure(
        self,
        image_id: str,
        distance_m: float,
        cell_size_mm: float,
    ) -> dict[str, Any]:
        self._validate_controls(distance_m, cell_size_mm)
        with self._cache_lock:
            stored = self._images.get(image_id)
            if stored is not None:
                self._images.move_to_end(image_id)
        if stored is None:
            raise ImageMeasurementError(
                "Uploaded image expired; upload it again to rerun detection.", status_code=404
            )
        return self._render(image_id, stored, distance_m, cell_size_mm, inference_reused=True)

    def refine(
        self,
        image_id: str,
        x_fraction: float,
        y_fraction: float,
        distance_m: float,
        cell_size_mm: float,
    ) -> dict[str, Any]:
        """Replace an ambiguous automatic mask using one foreground click."""
        self._validate_controls(distance_m, cell_size_mm)
        if (
            not math.isfinite(x_fraction)
            or not math.isfinite(y_fraction)
            or not 0.0 <= x_fraction <= 1.0
            or not 0.0 <= y_fraction <= 1.0
        ):
            raise ImageMeasurementError("Object point must lie inside the displayed image.")
        with self._cache_lock:
            stored = self._images.get(image_id)
            if stored is not None:
                self._images.move_to_end(image_id)
        if stored is None:
            raise ImageMeasurementError(
                "Uploaded image expired; upload it again to correct the mask.", status_code=404
            )

        prompt_method = getattr(self._segmenter, "segment_at_point", None)
        if not callable(prompt_method):
            raise ImageMeasurementError(
                "Point correction requires the configured SAM2 fallback model.", status_code=503
            )
        height, width = stored.frame.shape[:2]
        x = min(width - 1, round(x_fraction * (width - 1)))
        y = min(height - 1, round(y_fraction * (height - 1)))
        with self._model_lock:
            raw_segmentation = prompt_method(stored.frame, x, y)
        mask = clean_binary_mask(
            raw_segmentation.mask,
            self._mask_config.morphology_kernel_size,
            self._mask_config.opening_iterations,
            self._mask_config.closing_iterations,
        )
        mask = largest_component(mask)
        quality_rejected = raw_segmentation.quality_score < self.minimum_accepted_quality
        corrected = replace(
            stored,
            mask=mask,
            confidence=raw_segmentation.confidence,
            class_id=raw_segmentation.class_id,
            class_name=raw_segmentation.class_name,
            model_source=raw_segmentation.model_source,
            quality_score=raw_segmentation.quality_score,
            selection_reason=raw_segmentation.selection_reason,
            quality_rejected=quality_rejected,
        )
        with self._cache_lock:
            self._images[image_id] = corrected
        return self._render(
            image_id,
            corrected,
            distance_m,
            cell_size_mm,
            inference_reused=False,
        )

    def render_image(self, render_id: str) -> bytes | None:
        with self._cache_lock:
            payload = self._renders.get(render_id)
            if payload is not None:
                self._renders.move_to_end(render_id)
            return payload

    def save_feedback(self, image_id: str, split: str) -> dict[str, Any]:
        """Persist a user-approved image and mask as a supervised YOLO example."""
        if split not in {"train", "val", "test"}:
            raise ImageMeasurementError("Feedback split must be train, val, or test.")
        with self._cache_lock:
            stored = self._images.get(image_id)
            if stored is not None:
                self._images.move_to_end(image_id)
        if stored is None:
            raise ImageMeasurementError(
                "Uploaded image expired; upload it again before approving its mask.",
                status_code=404,
            )
        if not np.any(stored.mask):
            raise ImageMeasurementError("A non-empty object mask is required before approval.")
        polygon = largest_yolo_polygon(stored.mask)
        if polygon is None:
            raise ImageMeasurementError(
                "The approved mask is too small to become a training label."
            )

        with self._feedback_lock:
            existing_split = self._feedback_split(image_id)
            if existing_split is not None and existing_split != split:
                raise ImageMeasurementError(
                    f"This image is already assigned to the {existing_split} split.",
                    status_code=409,
                )
            paths = self._feedback_paths(image_id, split)
            for path in paths.values():
                path.parent.mkdir(parents=True, exist_ok=True)
            image_ok, image_bytes = cv2.imencode(".png", stored.frame)
            mask_ok, mask_bytes = cv2.imencode(".png", stored.mask)
            if not image_ok or not mask_ok:
                raise ImageMeasurementError("Could not encode the approved training example.")
            paths["image"].write_bytes(image_bytes.tobytes())
            paths["mask"].write_bytes(mask_bytes.tobytes())
            paths["label"].write_text(
                "0 " + " ".join(f"{coordinate:.6f}" for coordinate in polygon) + "\n",
                encoding="utf-8",
            )
            paths["metadata"].write_text(
                json.dumps(
                    {
                        "image_id": image_id,
                        "original_filename": stored.filename,
                        "split": split,
                        "approved_at": datetime.now(UTC).isoformat(),
                        "model_source": stored.model_source,
                        "confidence": stored.confidence,
                        "quality_score": stored.quality_score,
                        "selection_reason": stored.selection_reason,
                        "image_width": int(stored.frame.shape[1]),
                        "image_height": int(stored.frame.shape[0]),
                        "mask_pixel_count": int(np.count_nonzero(stored.mask)),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            self._write_feedback_dataset_files()
            feedback_count = self._feedback_count()
        return {
            "saved": True,
            "updated": existing_split is not None,
            "image_id": image_id,
            "split": split,
            "feedback_count": feedback_count,
            "image": paths["image"].relative_to(self.feedback_directory).as_posix(),
            "label": paths["label"].relative_to(self.feedback_directory).as_posix(),
            "mask": paths["mask"].relative_to(self.feedback_directory).as_posix(),
            "message": (
                "Approved mask updated in the target-domain dataset."
                if existing_split is not None
                else "Approved mask saved to the target-domain dataset."
            ),
        }

    def _render(
        self,
        image_id: str,
        stored: _StoredSegmentation,
        distance_m: float,
        cell_size_mm: float,
        *,
        inference_reused: bool,
    ) -> dict[str, Any]:
        distance_mm = distance_m * 1000.0
        grid_config = self._grid_config.model_copy(
            update={"target_cell_size_mm": cell_size_mm, "mode": "grid"}
        )
        warnings = [
            "Distance is manually injected; the separate laser sensor is not connected here.",
            "Physical accuracy requires this image to come from the calibrated camera and the "
            "distance to lie on the segmented object's surface.",
        ]
        if stored.quality_rejected:
            warnings.append(
                "Object outline is shown, but physical measurement was withheld because mask "
                "quality is below the configured quality gate threshold."
            )
        frame_height, frame_width = stored.frame.shape[:2]
        if (
            frame_width != self._base_intrinsics.image_width
            or frame_height != self._base_intrinsics.image_height
        ):
            warnings.append("Camera intrinsics were scaled to the uploaded image dimensions.")
        calibrated_aspect = self._base_intrinsics.image_width / self._base_intrinsics.image_height
        frame_aspect = frame_width / frame_height
        if abs(frame_aspect - calibrated_aspect) / calibrated_aspect > 0.01:
            warnings.append(
                "Uploaded image aspect ratio differs from calibration; physical dimensions are "
                "not traceable."
            )

        measurement_mask = np.zeros_like(stored.mask) if stored.quality_rejected else stored.mask
        measurement = measure_segmented_mask(
            measurement_mask,
            distance_mm,
            stored.confidence,
            stored.intrinsics,
            grid_config,
            tuple(warnings),
        )
        cell_width, cell_height = physical_cell_size_to_pixels(
            cell_size_mm,
            distance_mm,
            stored.intrinsics,
            grid_config.min_pixel_cell_size,
            grid_config.max_pixel_cell_size,
        )
        annotated = draw_measurement_overlay(stored.frame, stored.mask, measurement)
        success, encoded = cv2.imencode(
            ".jpg",
            annotated,
            [int(cv2.IMWRITE_JPEG_QUALITY), 91],
        )
        if not success:
            raise ImageMeasurementError("Could not encode the annotated result.", status_code=500)
        render_id = uuid4().hex
        with self._cache_lock:
            self._renders[render_id] = encoded.tobytes()
            self._trim_cache(self._renders, self._cache_size * 4)

        class_name = stored.class_name or (
            str(stored.class_id) if stored.class_id is not None else "object"
        )
        return {
            "image_id": image_id,
            "render_id": render_id,
            "annotated_url": f"/measurement-image/{render_id}.jpg",
            "filename": stored.filename,
            "image_width": frame_width,
            "image_height": frame_height,
            "detected": measurement.is_valid,
            "is_valid": measurement.is_valid,
            "selection": stored.selection_reason or "main-object mask",
            "class_id": stored.class_id,
            "class_name": class_name,
            "confidence": stored.confidence,
            "model_source": stored.model_source,
            "quality_score": stored.quality_score,
            "selection_reason": stored.selection_reason,
            "quality_rejected": stored.quality_rejected,
            "distance_m": distance_m,
            "distance_mm": distance_mm,
            "cell_size_mm": cell_size_mm,
            "cell_width_px": cell_width,
            "cell_height_px": cell_height,
            "cell_count": len(measurement.accepted_quadtree_cells),
            "estimated_width_mm": measurement.estimated_width_mm,
            "estimated_height_mm": measurement.estimated_height_mm,
            "visible_area_mm2": measurement.visible_area_mm2,
            "grid_area_mm2": measurement.quadtree_area_mm2,
            "mask_pixel_count": int(np.count_nonzero(stored.mask)),
            "mask_fraction": np.count_nonzero(stored.mask) / float(frame_width * frame_height),
            "warnings": list(measurement.warnings),
            "inference_reused": inference_reused,
            "method": "calibrated pinhole projection",
        }

    def _decode_image(self, image_bytes: bytes) -> UInt8Image:
        if not image_bytes:
            raise ImageMeasurementError("Choose a non-empty JPEG, PNG, or WebP image.")
        if len(image_bytes) > self.max_upload_bytes:
            limit_mb = self.max_upload_bytes / (1024 * 1024)
            raise ImageMeasurementError(
                f"Image exceeds the {limit_mb:.0f} MB upload limit.", status_code=413
            )
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None or decoded.ndim != 3 or decoded.shape[2] != 3:
            raise ImageMeasurementError("The uploaded file is not a decodable image.")
        height, width = decoded.shape[:2]
        if width < 32 or height < 32:
            raise ImageMeasurementError("Image dimensions must be at least 32 x 32 pixels.")
        if width * height > self.max_image_pixels:
            raise ImageMeasurementError(
                f"Decoded image exceeds the {self.max_image_pixels:,}-pixel safety limit.",
                status_code=413,
            )
        return np.asarray(decoded, dtype=np.uint8)

    @staticmethod
    def _safe_filename(filename: str) -> str:
        cleaned = "".join(character for character in Path(filename).name if character.isprintable())
        return cleaned[:120] or "uploaded-image"

    @staticmethod
    def _validate_controls(distance_m: float, cell_size_mm: float) -> None:
        if not math.isfinite(distance_m) or not MIN_DISTANCE_M <= distance_m <= MAX_DISTANCE_M:
            raise ImageMeasurementError(
                f"Distance must be between {MIN_DISTANCE_M:.2f} m and {MAX_DISTANCE_M:.0f} m."
            )
        if (
            not math.isfinite(cell_size_mm)
            or not MIN_CELL_SIZE_MM <= cell_size_mm <= MAX_CELL_SIZE_MM
        ):
            raise ImageMeasurementError(
                f"Cell size must be between {MIN_CELL_SIZE_MM:.1f} mm and "
                f"{MAX_CELL_SIZE_MM:.0f} mm."
            )

    def _feedback_paths(self, image_id: str, split: str) -> dict[str, Path]:
        return {
            "image": self.feedback_directory / "images" / split / f"{image_id}.png",
            "label": self.feedback_directory / "labels" / split / f"{image_id}.txt",
            "mask": self.feedback_directory / "masks" / split / f"{image_id}.png",
            "metadata": self.feedback_directory / "metadata" / split / f"{image_id}.json",
        }

    def _feedback_split(self, image_id: str) -> str | None:
        for split in ("train", "val", "test"):
            if self._feedback_paths(image_id, split)["metadata"].is_file():
                return split
        return None

    def _feedback_count(self) -> int:
        metadata = self.feedback_directory / "metadata"
        return sum(1 for path in metadata.rglob("*.json") if path.is_file())

    def _write_feedback_dataset_files(self) -> None:
        for split in ("train", "val", "test"):
            (self.feedback_directory / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.feedback_directory / "labels" / split).mkdir(parents=True, exist_ok=True)
        dataset = (
            f"path: {self.feedback_directory.as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            "  0: object\n"
        )
        (self.feedback_directory / "dataset.yaml").write_text(dataset, encoding="utf-8")
        split_counts = {
            split: sum(
                1
                for path in (self.feedback_directory / "metadata" / split).glob("*.json")
                if path.is_file()
            )
            for split in ("train", "val", "test")
        }
        (self.feedback_directory / "source_manifest.json").write_text(
            json.dumps(
                {
                    "source": "User-approved target-domain masks from the localhost UI",
                    "split_counts": split_counts,
                    "training_class": "object",
                    "notes": [
                        "Only explicitly approved masks are stored.",
                        "Keep test examples held out from training and threshold selection.",
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _trim_cache(cache: OrderedDict[str, Any], maximum_size: int) -> None:
        while len(cache) > maximum_size:
            cache.popitem(last=False)

    def _point_correction_available(self) -> bool:
        declared = getattr(self._segmenter, "point_correction_available", None)
        if declared is not None:
            return bool(declared)
        return callable(getattr(self._segmenter, "segment_at_point", None))
