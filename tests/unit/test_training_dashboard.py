from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from size_estimator.training.dashboard import (
    DASHBOARD_HTML,
    build_parser,
    build_training_status,
    list_run_images,
    read_dataset_sample,
    read_preview_metadata,
    read_training_results,
)


def test_dashboard_contains_interactive_upload_measurement_workspace() -> None:
    assert 'data-testid="measurement-ui"' in DASHBOARD_HTML
    assert 'data-testid="image-upload"' in DASHBOARD_HTML
    assert 'data-testid="replace-image"' in DASHBOARD_HTML
    assert "Upload another image" in DASHBOARD_HTML
    assert 'data-testid="measurement-distance-input"' in DASHBOARD_HTML
    assert 'data-testid="measurement-distance-range"' in DASHBOARD_HTML
    assert "/api/measurement/upload" in DASHBOARD_HTML
    assert "/api/measurement/remeasure" in DASHBOARD_HTML
    assert "Detected mask" in DASHBOARD_HTML
    assert "Size measurements" in DASHBOARD_HTML
    assert "Training progress" not in DASHBOARD_HTML
    assert "/api/measurement/refine" not in DASHBOARD_HTML
    assert "/api/measurement/feedback" not in DASHBOARD_HTML


def test_dashboard_defaults_to_port_3001() -> None:
    assert build_parser().parse_args([]).port == 3001


def write_results(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "epoch",
                "time",
                "metrics/precision(M)",
                "metrics/recall(M)",
                "metrics/mAP50(M)",
                "metrics/mAP50-95(M)",
            ]
        )
        writer.writerow([1, 100, 0.4, 0.3, 0.35, 0.2])
        writer.writerow([2, 220, 0.5, 0.45, 0.55, 0.32])


def test_results_are_parsed_into_dashboard_fields(tmp_path: Path) -> None:
    results_path = tmp_path / "results.csv"
    write_results(results_path)

    results = read_training_results(results_path)

    assert results[-1]["epoch"] == 2
    assert results[-1]["mask_map50"] == pytest.approx(0.55)
    assert results[-1]["mask_map50_95"] == pytest.approx(0.32)


@patch("size_estimator.training.dashboard.read_gpu_status", return_value=None)
def test_status_reports_progress_best_epoch_and_eta(_gpu: object, tmp_path: Path) -> None:
    write_results(tmp_path / "results.csv")

    status = build_training_status(tmp_path, total_epochs=10)

    assert status["state"] == "active"
    assert status["current_epoch"] == 2
    assert status["progress_percent"] == pytest.approx(20.0)
    assert status["epoch_seconds"] == pytest.approx(120.0)
    assert status["eta_seconds"] == pytest.approx(960.0)
    assert status["best"]["epoch"] == 2


@patch("size_estimator.training.dashboard.read_gpu_status", return_value=None)
def test_old_incomplete_run_is_reported_as_waiting(_gpu: object, tmp_path: Path) -> None:
    results_path = tmp_path / "results.csv"
    write_results(results_path)
    old = time.time() - 16 * 60
    results_path.touch()
    import os

    os.utime(results_path, (old, old))

    status = build_training_status(tmp_path, total_epochs=10)

    assert status["state"] == "stale"


def test_processed_preview_reports_injected_distance_and_cell_size(tmp_path: Path) -> None:
    (tmp_path / "example.png").write_bytes(b"not-decoded-by-metadata-reader")
    (tmp_path / "example.json").write_text(
        json.dumps(
            {
                "distance_mm": 750.0,
                "accepted_quadtree_cells": [
                    {"width": 13, "height": 19},
                    {"width": 13, "height": 19},
                    {"width": 14, "height": 20},
                ],
            }
        ),
        encoding="utf-8",
    )

    preview = read_preview_metadata(tmp_path)

    assert preview is not None
    assert preview["distance_mm"] == 750.0
    assert preview["cell_width_px"] == 13
    assert preview["cell_height_px"] == 19
    assert preview["cell_count"] == 3
    assert int(preview["modified_ns"]) > 0


def test_training_visuals_include_batches_and_diagnostics(tmp_path: Path) -> None:
    (tmp_path / "train_batch0.jpg").write_bytes(b"jpeg")
    (tmp_path / "results.png").write_bytes(b"png")
    (tmp_path / "not-public.txt").write_text("private", encoding="utf-8")

    images = list_run_images(tmp_path)

    assert {image["name"] for image in images} == {"train_batch0.jpg", "results.png"}
    assert all(str(image["url"]).startswith("/run-image/") for image in images)


def test_dataset_sample_selects_largest_object_mask(tmp_path: Path) -> None:
    image_path = tmp_path / "images" / "train" / "sample.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"jpeg")
    label_path = tmp_path / "labels" / "train" / "sample.txt"
    label_path.parent.mkdir(parents=True)
    label_path.write_text(
        "0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n",
        encoding="utf-8",
    )

    sample = read_dataset_sample(tmp_path, image_path, 4)

    assert sample is not None
    assert sample["instances"] == 2
    assert sample["main_mask_fraction"] == pytest.approx(0.36)
    assert sample["image_url"].startswith("/dataset-image/4")
