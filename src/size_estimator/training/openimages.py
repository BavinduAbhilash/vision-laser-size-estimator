from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from size_estimator.domain.models import UInt8Image

OPEN_IMAGES_SEGMENTATION_CSV_URL = (
    "https://storage.googleapis.com/openimages/v5/validation-annotations-object-segmentation.csv"
)
OPEN_IMAGES_MASK_ARCHIVE_URL = (
    "https://storage.googleapis.com/openimages/v5/validation-masks/validation-masks-{prefix}.zip"
)
OPEN_IMAGES_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
OPEN_IMAGES_CLASS_NAMES_URL = (
    "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
)
OPEN_IMAGES_LICENSE_URL = "https://storage.googleapis.com/openimages/web/factsfigures_v7.html"
HEX_PREFIXES = tuple("0123456789abcdef")


@dataclass(frozen=True, slots=True)
class OpenImagesAnnotation:
    image_id: str
    mask_path: str
    label_name: str
    box_area_fraction: float


@dataclass(frozen=True, slots=True)
class PreparedDatasetSummary:
    output_root: Path
    selected_images: int
    downloaded_images: int
    written_instances: int
    source_classes: int
    split_counts: dict[str, int]
    scale_bin_counts: dict[str, int]


def prepare_openimages_dataset(
    output_root: Path,
    work_directory: Path,
    *,
    maximum_images: int,
    workers: int,
    seed: int,
    prefixes: tuple[str, ...] = HEX_PREFIXES,
) -> PreparedDatasetSummary:
    """Download and convert an Open Images subset into one-class YOLO polygons."""
    if maximum_images <= 0:
        raise ValueError("maximum_images must be positive")
    if workers <= 0:
        raise ValueError("workers must be positive")
    invalid_prefixes = sorted(set(prefixes) - set(HEX_PREFIXES))
    if invalid_prefixes:
        raise ValueError(f"Invalid mask archive prefix(es): {', '.join(invalid_prefixes)}")

    output_root = output_root.resolve()
    work_directory = work_directory.resolve()
    work_directory.mkdir(parents=True, exist_ok=True)
    annotation_path = work_directory / "validation-annotations-object-segmentation.csv"
    class_names_path = work_directory / "oidv7-class-descriptions-boxable.csv"
    _download_file(OPEN_IMAGES_SEGMENTATION_CSV_URL, annotation_path)
    _download_file(OPEN_IMAGES_CLASS_NAMES_URL, class_names_path)

    masks_directory = work_directory / "validation-masks"
    masks_directory.mkdir(parents=True, exist_ok=True)
    for prefix in prefixes:
        archive_path = work_directory / f"validation-masks-{prefix}.zip"
        _download_file(OPEN_IMAGES_MASK_ARCHIVE_URL.format(prefix=prefix), archive_path)
        _extract_zip_safely(archive_path, masks_directory)

    annotations_by_image = load_openimages_annotations(annotation_path, prefixes)
    selected_ids, scale_bins = select_balanced_image_ids(
        annotations_by_image, maximum_images=maximum_images, seed=seed
    )
    split_by_image = {image_id: deterministic_split(image_id, seed) for image_id in selected_ids}
    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    downloaded_ids = _download_selected_images(
        selected_ids, split_by_image, output_root, workers=workers
    )
    source_class_counts: Counter[str] = Counter()
    written_instances = 0
    for image_id in downloaded_ids:
        split = split_by_image[image_id]
        image_path = output_root / "images" / split / f"{image_id}.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        height, width = frame.shape[:2]
        label_lines: list[str] = []
        for annotation in annotations_by_image[image_id]:
            raw_mask = cv2.imread(str(masks_directory / annotation.mask_path), cv2.IMREAD_GRAYSCALE)
            if raw_mask is None:
                continue
            mask_height, mask_width = raw_mask.shape
            image_aspect_ratio = width / height
            mask_aspect_ratio = mask_width / mask_height
            if abs(image_aspect_ratio - mask_aspect_ratio) / image_aspect_ratio > 0.01:
                continue
            mask = np.asarray(raw_mask, dtype=np.uint8)
            polygon = largest_yolo_polygon(mask)
            if polygon is None:
                continue
            label_lines.append("0 " + " ".join(f"{coordinate:.6f}" for coordinate in polygon))
            source_class_counts[annotation.label_name] += 1
            written_instances += 1
        label_path = output_root / "labels" / split / f"{image_id}.txt"
        label_text = "\n".join(label_lines)
        if label_text:
            label_text += "\n"
        label_path.write_text(label_text, encoding="utf-8")

    class_names = _load_class_names(class_names_path)
    split_counts = Counter(split_by_image[image_id] for image_id in downloaded_ids)
    manifest = {
        "source": "Open Images V7 validation instance-segmentation masks",
        "source_url": "https://storage.googleapis.com/openimages/web/download_v7.html",
        "license_information_url": OPEN_IMAGES_LICENSE_URL,
        "selection_seed": seed,
        "selected_images": len(selected_ids),
        "downloaded_images": len(downloaded_ids),
        "written_instances": written_instances,
        "split_counts": dict(sorted(split_counts.items())),
        "scale_bin_counts": dict(sorted(scale_bins.items())),
        "source_class_counts": {
            class_names.get(class_id, class_id): count
            for class_id, count in source_class_counts.most_common()
        },
        "training_class": "object",
        "notes": [
            "All source categories are intentionally relabeled as one generic object class.",
            "Public images do not contain laser distance metadata; distance is post-processing.",
            "Open Images annotations are CC BY 4.0; verify each source image license "
            "before redistribution.",
        ],
    }
    (output_root / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (output_root / "dataset.yaml").write_text(
        f"path: {output_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: object\n",
        encoding="utf-8",
    )
    return PreparedDatasetSummary(
        output_root=output_root,
        selected_images=len(selected_ids),
        downloaded_images=len(downloaded_ids),
        written_instances=written_instances,
        source_classes=len(source_class_counts),
        split_counts=dict(split_counts),
        scale_bin_counts=dict(scale_bins),
    )


def load_openimages_annotations(
    annotation_path: Path,
    prefixes: tuple[str, ...] = HEX_PREFIXES,
) -> dict[str, tuple[OpenImagesAnnotation, ...]]:
    allowed_prefixes = set(prefixes)
    grouped: defaultdict[str, list[OpenImagesAnnotation]] = defaultdict(list)
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as annotation_file:
        reader = csv.DictReader(annotation_file)
        required = {
            "ImageID",
            "MaskPath",
            "LabelName",
            "BoxXMin",
            "BoxXMax",
            "BoxYMin",
            "BoxYMax",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Open Images annotation CSV has unexpected columns")
        for row in reader:
            image_id = row["ImageID"].lower()
            if not image_id or image_id[0] not in allowed_prefixes:
                continue
            width = max(0.0, float(row["BoxXMax"]) - float(row["BoxXMin"]))
            height = max(0.0, float(row["BoxYMax"]) - float(row["BoxYMin"]))
            grouped[image_id].append(
                OpenImagesAnnotation(
                    image_id=image_id,
                    mask_path=row["MaskPath"],
                    label_name=row["LabelName"],
                    box_area_fraction=width * height,
                )
            )
    return {image_id: tuple(annotations) for image_id, annotations in grouped.items()}


def select_balanced_image_ids(
    annotations_by_image: Mapping[str, tuple[OpenImagesAnnotation, ...]],
    *,
    maximum_images: int,
    seed: int,
) -> tuple[tuple[str, ...], Counter[str]]:
    """Round-robin across projected object-size bins to retain near/far visual scales."""
    bins: dict[str, list[str]] = {"small": [], "medium": [], "large": []}
    for image_id, image_annotations in annotations_by_image.items():
        largest_area = max(annotation.box_area_fraction for annotation in image_annotations)
        if largest_area < 0.02:
            bins["small"].append(image_id)
        elif largest_area < 0.2:
            bins["medium"].append(image_id)
        else:
            bins["large"].append(image_id)

    rng = random.Random(seed)
    for values in bins.values():
        values.sort()
        rng.shuffle(values)
    selected: list[str] = []
    while len(selected) < min(maximum_images, len(annotations_by_image)):
        made_progress = False
        for name in ("small", "medium", "large"):
            if bins[name]:
                selected.append(bins[name].pop())
                made_progress = True
                if len(selected) >= maximum_images:
                    break
        if not made_progress:
            break
    counts = Counter(scale_bin(annotations_by_image[image_id]) for image_id in selected)
    return tuple(selected), counts


def scale_bin(annotations: tuple[OpenImagesAnnotation, ...]) -> str:
    largest_area = max(annotation.box_area_fraction for annotation in annotations)
    if largest_area < 0.02:
        return "small"
    if largest_area < 0.2:
        return "medium"
    return "large"


def deterministic_split(image_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def largest_yolo_polygon(mask: UInt8Image) -> tuple[float, ...] | None:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 4.0:
        return None
    perimeter = cv2.arcLength(contour, True)
    simplified = cv2.approxPolyDP(contour, max(0.5, perimeter * 0.0005), True)
    points = simplified.reshape(-1, 2)
    if len(points) < 3:
        return None
    height, width = mask.shape
    coordinates: list[float] = []
    for x, y in points:
        coordinates.extend(
            (min(max(float(x) / width, 0.0), 1.0), min(max(float(y) / height, 0.0), 1.0))
        )
    return tuple(coordinates)


def _download_selected_images(
    selected_ids: tuple[str, ...],
    split_by_image: dict[str, str],
    output_root: Path,
    *,
    workers: int,
) -> tuple[str, ...]:
    def download(image_id: str) -> tuple[str, bool]:
        split = split_by_image[image_id]
        destination = output_root / "images" / split / f"{image_id}.jpg"
        try:
            _download_file(OPEN_IMAGES_IMAGE_URL.format(image_id=image_id), destination)
            return image_id, cv2.imread(str(destination), cv2.IMREAD_COLOR) is not None
        except (OSError, TimeoutError, urllib.error.URLError):
            return image_id, False

    completed: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(download, image_id): image_id for image_id in selected_ids}
        for index, future in enumerate(as_completed(futures), start=1):
            image_id, success = future.result()
            if success:
                completed.append(image_id)
            if index % 250 == 0 or index == len(futures):
                print(f"Downloaded/verified {index}/{len(futures)} images ({len(completed)} valid)")
    return tuple(sorted(completed))


def _download_file(url: str, destination: Path, attempts: int = 3) -> None:
    if destination.is_file() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: OSError | None = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "size-estimator/0.1"})
            with (
                urllib.request.urlopen(request, timeout=90) as response,
                partial.open("wb") as file,
            ):
                shutil.copyfileobj(response, file, length=1024 * 1024)
            os.replace(partial, destination)
            return
        except (OSError, TimeoutError, urllib.error.URLError) as error:
            last_error = error
            if partial.exists():
                partial.unlink()
            if attempt < attempts:
                time.sleep(float(attempt))
    raise OSError(f"Unable to download {url}: {last_error}")


def _extract_zip_safely(archive_path: Path, destination: Path) -> None:
    marker = destination / f".{archive_path.stem}.complete"
    if marker.is_file():
        return
    destination_root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination_root):
                raise ValueError(f"Unsafe path in archive {archive_path}: {member.filename}")
        archive.extractall(destination)
    marker.touch()


def _load_class_names(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as class_file:
        return {row[0]: row[1] for row in csv.reader(class_file) if len(row) >= 2}
