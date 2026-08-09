from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from size_estimator.config import MaskConfig, QuadtreeConfig
from size_estimator.domain.models import CameraIntrinsics, SegmentationResult, UInt8Image
from size_estimator.training.dashboard import make_handler
from size_estimator.training.image_measurement import (
    ImageMeasurementError,
    ImageMeasurementService,
)


class RectangleSegmenter:
    def __init__(self, *, detected: bool = True) -> None:
        self.loaded = False
        self.detected = detected
        self.segment_calls = 0

    def load(self) -> None:
        self.loaded = True

    def segment(self, frame: UInt8Image) -> SegmentationResult:
        assert self.loaded
        self.segment_calls += 1
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if not self.detected:
            return SegmentationResult(mask=mask, confidence=0.0)
        cv2.rectangle(mask, (20, 30), (79, 69), 255, -1)
        return SegmentationResult(mask=mask, confidence=0.91, class_id=0, class_name="object")


class PointRectangleSegmenter(RectangleSegmenter):
    def __init__(self) -> None:
        super().__init__()
        self.point: tuple[int, int] | None = None

    def segment_at_point(self, frame: UInt8Image, x: int, y: int) -> SegmentationResult:
        self.point = (x, y)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (89, 89), 255, -1)
        return SegmentationResult(
            mask=mask,
            confidence=0.97,
            class_name="selected object",
            model_source="sam2-point-prompt",
            quality_score=0.9,
        )


class LowQualityRectangleSegmenter(RectangleSegmenter):
    def segment(self, frame: UInt8Image) -> SegmentationResult:
        detected = super().segment(frame)
        return SegmentationResult(
            mask=detected.mask,
            confidence=0.2,
            class_name="tentative object",
            model_source="trained-yolo",
            quality_score=0.1,
        )


def calibration() -> CameraIntrinsics:
    return CameraIntrinsics(
        image_width=100,
        image_height=100,
        fx=100.0,
        fy=100.0,
        cx=50.0,
        cy=50.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error=0.0,
        checkerboard_columns=9,
        checkerboard_rows=6,
        checker_square_size_mm=25.0,
    )


def encoded_image(width: int = 100, height: int = 100) -> bytes:
    image = np.full((height, width, 3), 215, dtype=np.uint8)
    cv2.rectangle(image, (20, 30), (79, 69), (20, 90, 180), -1)
    success, encoded = cv2.imencode(".png", image)
    assert success
    return encoded.tobytes()


def service(
    segmenter: RectangleSegmenter | None = None,
    feedback_directory: Path = Path("data/feedback"),
) -> ImageMeasurementService:
    return ImageMeasurementService(
        segmenter=segmenter or RectangleSegmenter(),
        intrinsics=calibration(),
        mask_config=MaskConfig(
            morphology_kernel_size=1,
            opening_iterations=0,
            closing_iterations=0,
        ),
        grid_config=QuadtreeConfig(
            mode="grid",
            target_cell_size_mm=100.0,
            min_pixel_cell_size=1,
            max_pixel_cell_size=96,
        ),
        feedback_directory=feedback_directory,
    )


def test_upload_runs_model_once_and_distance_update_reuses_mask() -> None:
    segmenter = RectangleSegmenter()
    estimator = service(segmenter)

    first = estimator.analyze(encoded_image(), "sample.png", 1.0, 100.0)
    second = estimator.remeasure(str(first["image_id"]), 2.0, 100.0)

    assert first["detected"] is True
    assert first["class_name"] == "object"
    assert first["confidence"] == pytest.approx(0.91)
    assert first["estimated_width_mm"] == pytest.approx(600.0)
    assert first["estimated_height_mm"] == pytest.approx(400.0)
    assert first["cell_width_px"] == 10
    assert second["estimated_width_mm"] == pytest.approx(1200.0)
    assert second["estimated_height_mm"] == pytest.approx(800.0)
    assert second["visible_area_mm2"] == pytest.approx(first["visible_area_mm2"] * 4)
    assert second["cell_width_px"] == 5
    assert second["inference_reused"] is True
    assert segmenter.segment_calls == 1
    rendered = estimator.render_image(str(second["render_id"]))
    assert rendered is not None
    assert rendered.startswith(b"\xff\xd8")


def test_no_detection_returns_auditable_invalid_result() -> None:
    estimator = service(RectangleSegmenter(detected=False))

    result = estimator.analyze(encoded_image(), "empty.png", 0.01, 12.0)

    assert result["detected"] is False
    assert result["estimated_width_mm"] == 0.0
    assert result["cell_width_px"] == 96
    assert any("No object" in warning for warning in result["warnings"])


def test_low_quality_outline_remains_visible_while_size_is_withheld() -> None:
    estimator = service(LowQualityRectangleSegmenter())

    result = estimator.analyze(encoded_image(), "tentative.png", 1.0, 12.0)

    assert result["detected"] is False
    assert result["quality_rejected"] is True
    assert result["mask_pixel_count"] > 0
    assert result["mask_fraction"] > 0.0
    assert result["estimated_width_mm"] == 0.0
    assert any("quality gate" in warning for warning in result["warnings"])


def test_upload_validation_rejects_bad_images_ranges_and_expired_ids() -> None:
    estimator = service()

    with pytest.raises(ImageMeasurementError, match="non-empty"):
        estimator.analyze(b"", "empty.jpg", 1.0, 12.0)
    with pytest.raises(ImageMeasurementError, match=r"0\.01 m"):
        estimator.analyze(encoded_image(), "sample.png", 0.009, 12.0)
    with pytest.raises(ImageMeasurementError, match="decodable"):
        estimator.analyze(b"not an image", "sample.png", 1.0, 12.0)
    with pytest.raises(ImageMeasurementError, match="expired"):
        estimator.remeasure("missing", 1.0, 12.0)


def test_aspect_ratio_mismatch_is_reported() -> None:
    estimator = service()

    result = estimator.analyze(encoded_image(width=200, height=100), "wide.png", 1.0, 12.0)

    assert any("aspect ratio differs" in warning for warning in result["warnings"])


def test_point_correction_replaces_cached_mask_and_preserves_distance_controls() -> None:
    segmenter = PointRectangleSegmenter()
    estimator = service(segmenter)
    first = estimator.analyze(encoded_image(), "sample.png", 1.0, 100.0)

    corrected = estimator.refine(str(first["image_id"]), 0.25, 0.75, 2.0, 100.0)

    assert segmenter.point == (25, 74)
    assert corrected["model_source"] == "sam2-point-prompt"
    assert corrected["mask_pixel_count"] > first["mask_pixel_count"]
    assert corrected["distance_m"] == 2.0
    assert estimator.describe()["point_correction_available"] is True


def test_approved_mask_is_saved_as_target_domain_training_data(tmp_path: Path) -> None:
    feedback_directory = tmp_path / "feedback"
    estimator = service(feedback_directory=feedback_directory)
    result = estimator.analyze(encoded_image(), "camera sample.png", 1.0, 100.0)

    saved = estimator.save_feedback(str(result["image_id"]), "train")

    image_path = feedback_directory / str(saved["image"])
    label_path = feedback_directory / str(saved["label"])
    mask_path = feedback_directory / str(saved["mask"])
    label_tokens = label_path.read_text(encoding="utf-8").split()
    assert saved["saved"] is True
    assert saved["updated"] is False
    assert saved["feedback_count"] == 1
    assert cv2.imread(str(image_path), cv2.IMREAD_COLOR) is not None
    assert np.count_nonzero(cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)) > 0
    assert label_tokens[0] == "0"
    assert all(0.0 <= float(value) <= 1.0 for value in label_tokens[1:])
    assert (feedback_directory / "dataset.yaml").is_file()
    manifest = json.loads((feedback_directory / "source_manifest.json").read_text())
    assert manifest["split_counts"] == {"train": 1, "val": 0, "test": 0}
    assert estimator.describe()["feedback_count"] == 1

    updated = estimator.save_feedback(str(result["image_id"]), "train")
    assert updated["updated"] is True
    with pytest.raises(ImageMeasurementError, match="already assigned"):
        estimator.save_feedback(str(result["image_id"]), "test")


def test_empty_mask_cannot_be_approved(tmp_path: Path) -> None:
    estimator = service(
        RectangleSegmenter(detected=False),
        feedback_directory=tmp_path / "feedback",
    )
    result = estimator.analyze(encoded_image(), "empty.png", 1.0, 100.0)

    with pytest.raises(ImageMeasurementError, match="non-empty"):
        estimator.save_feedback(str(result["image_id"]), "train")


@contextmanager
def running_dashboard(
    tmp_path: Path,
    estimator: ImageMeasurementService,
) -> Iterator[str]:
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(tmp_path, 1, measurement_service=estimator),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def request_json(request: Request) -> dict[str, Any]:
    with urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def test_dashboard_upload_and_remeasure_endpoints(tmp_path: Path) -> None:
    estimator = service()
    with running_dashboard(tmp_path, estimator) as base_url:
        upload = Request(
            f"{base_url}/api/measurement/upload?distance_m=1&cell_size_mm=100",
            data=encoded_image(),
            method="POST",
            headers={"Content-Type": "image/png", "X-Filename": "sample.png"},
        )
        first = request_json(upload)
        remeasure = Request(
            f"{base_url}/api/measurement/remeasure",
            data=json.dumps(
                {
                    "image_id": first["image_id"],
                    "distance_m": 2.0,
                    "cell_size_mm": 100.0,
                }
            ).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        second = request_json(remeasure)
        with urlopen(f"{base_url}{second['annotated_url']}", timeout=5) as response:
            annotated = response.read()

    assert second["estimated_width_mm"] == pytest.approx(1200.0)
    assert second["inference_reused"] is True
    assert annotated.startswith(b"\xff\xd8")


def test_dashboard_point_correction_endpoint(tmp_path: Path) -> None:
    segmenter = PointRectangleSegmenter()
    with running_dashboard(tmp_path, service(segmenter)) as base_url:
        upload = Request(
            f"{base_url}/api/measurement/upload?distance_m=1&cell_size_mm=100",
            data=encoded_image(),
            method="POST",
            headers={"Content-Type": "image/png", "X-Filename": "sample.png"},
        )
        first = request_json(upload)
        correction = Request(
            f"{base_url}/api/measurement/refine",
            data=json.dumps(
                {
                    "image_id": first["image_id"],
                    "x_fraction": 0.5,
                    "y_fraction": 0.5,
                    "distance_m": 1.0,
                    "cell_size_mm": 100.0,
                }
            ).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        corrected = request_json(correction)

    assert corrected["model_source"] == "sam2-point-prompt"
    assert segmenter.point == (50, 50)


def test_dashboard_feedback_endpoint_saves_approved_mask(tmp_path: Path) -> None:
    estimator = service(feedback_directory=tmp_path / "feedback")
    with running_dashboard(tmp_path, estimator) as base_url:
        upload = Request(
            f"{base_url}/api/measurement/upload?distance_m=1&cell_size_mm=100",
            data=encoded_image(),
            method="POST",
            headers={"Content-Type": "image/png", "X-Filename": "sample.png"},
        )
        first = request_json(upload)
        approval = Request(
            f"{base_url}/api/measurement/feedback",
            data=json.dumps({"image_id": first["image_id"], "split": "val"}).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        saved = request_json(approval)

    assert saved["saved"] is True
    assert saved["split"] == "val"
    assert (tmp_path / "feedback" / str(saved["label"])).is_file()


def test_dashboard_rejects_cross_origin_upload(tmp_path: Path) -> None:
    with running_dashboard(tmp_path, service()) as base_url:
        request = Request(
            f"{base_url}/api/measurement/upload?distance_m=1&cell_size_mm=12",
            data=encoded_image(),
            method="POST",
            headers={"Content-Type": "image/png", "Origin": "https://example.com"},
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=5)

    assert error.value.code == 403
