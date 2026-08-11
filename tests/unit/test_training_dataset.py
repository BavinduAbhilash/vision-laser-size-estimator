from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from size_estimator.training.dataset import (
    DatasetValidationError,
    validate_yolo_segmentation_dataset,
)


def create_dataset(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "dataset"
    image_paths = [
        root / "images" / "train" / "near.jpg",
        root / "images" / "train" / "far.jpg",
        root / "images" / "val" / "middle.jpg",
    ]
    for image_path in image_paths:
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"image bytes are not decoded by the structural audit")
        label_path = Path(str(image_path).replace("images", "labels")).with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")

    metadata_path = root / "metadata.csv"
    with metadata_path.open("w", encoding="utf-8", newline="") as metadata_file:
        writer = csv.writer(metadata_file)
        writer.writerow(("image", "distance_mm"))
        writer.writerow(("images/train/near.jpg", "300"))
        writer.writerow(("images/train/far.jpg", "1200"))
        writer.writerow(("images/val/middle.jpg", "700"))

    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "path": "dataset",
                "train": "images/train",
                "val": "images/val",
                "names": {0: "measured_object"},
            }
        ),
        encoding="utf-8",
    )
    return config_path, root


def test_valid_dataset_reports_distance_ranges(tmp_path: Path) -> None:
    config_path, root = create_dataset(tmp_path)

    summary = validate_yolo_segmentation_dataset(config_path)

    assert summary.root == root
    assert summary.class_names == ("measured_object",)
    assert summary.image_count == 3
    assert summary.instance_count == 3
    train, val = summary.splits
    assert (train.minimum_distance_mm, train.maximum_distance_mm) == (300.0, 1200.0)
    assert (val.minimum_distance_mm, val.maximum_distance_mm) == (700.0, 700.0)


def test_polygon_coordinates_must_be_normalized(tmp_path: Path) -> None:
    config_path, root = create_dataset(tmp_path)
    (root / "labels" / "train" / "near.txt").write_text(
        "0 0.1 0.1 1.2 0.1 0.9 0.9\n", encoding="utf-8"
    )

    with pytest.raises(DatasetValidationError, match="normalized"):
        validate_yolo_segmentation_dataset(config_path)


def test_every_image_requires_distance_metadata(tmp_path: Path) -> None:
    config_path, root = create_dataset(tmp_path)
    metadata_lines = (root / "metadata.csv").read_text(encoding="utf-8").splitlines()
    (root / "metadata.csv").write_text("\n".join(metadata_lines[:-1]), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="missing 1 image"):
        validate_yolo_segmentation_dataset(config_path)


def test_distance_audit_can_be_explicitly_skipped(tmp_path: Path) -> None:
    config_path, root = create_dataset(tmp_path)
    (root / "metadata.csv").unlink()

    summary = validate_yolo_segmentation_dataset(config_path, require_distance_metadata=False)

    assert all(split.minimum_distance_mm is None for split in summary.splits)
