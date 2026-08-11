from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from size_estimator.training.openimages import (
    OpenImagesAnnotation,
    deterministic_split,
    largest_yolo_polygon,
    load_openimages_annotations,
    select_balanced_image_ids,
)


def annotation(image_id: str, area: float) -> OpenImagesAnnotation:
    return OpenImagesAnnotation(
        image_id=image_id,
        mask_path=f"{image_id}_mask.png",
        label_name="/m/object",
        box_area_fraction=area,
    )


def test_mask_is_converted_to_normalized_polygon() -> None:
    mask = np.zeros((100, 200), dtype=np.uint8)
    cv2.rectangle(mask, (20, 10), (180, 90), 255, -1)

    polygon = largest_yolo_polygon(mask)

    assert polygon is not None
    assert len(polygon) >= 6
    assert all(0.0 <= coordinate <= 1.0 for coordinate in polygon)
    assert min(polygon[::2]) == 0.1
    assert min(polygon[1::2]) == 0.1


def test_balanced_selection_retains_all_object_scales() -> None:
    annotations = {
        "0small": (annotation("0small", 0.01),),
        "1medium": (annotation("1medium", 0.1),),
        "2large": (annotation("2large", 0.4),),
        "3small": (annotation("3small", 0.015),),
    }

    selected, counts = select_balanced_image_ids(annotations, maximum_images=3, seed=7)

    assert len(selected) == 3
    assert counts == {"small": 1, "medium": 1, "large": 1}


def test_openimages_csv_loading_filters_archive_prefixes(tmp_path: Path) -> None:
    annotation_path = tmp_path / "annotations.csv"
    annotation_path.write_text(
        "MaskPath,ImageID,LabelName,BoxID,BoxXMin,BoxXMax,BoxYMin,BoxYMax\n"
        "0_mask.png,0abc,/m/a,box,0.1,0.6,0.2,0.8\n"
        "f_mask.png,fabc,/m/b,box,0.0,1.0,0.0,1.0\n",
        encoding="utf-8",
    )

    grouped = load_openimages_annotations(annotation_path, prefixes=("0",))

    assert tuple(grouped) == ("0abc",)
    assert grouped["0abc"][0].box_area_fraction == pytest.approx(0.3)


def test_split_is_stable_and_valid() -> None:
    first = deterministic_split("abcdef123", 2026)

    assert first in {"train", "val", "test"}
    assert deterministic_split("abcdef123", 2026) == first
