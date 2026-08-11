from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


class DatasetValidationError(ValueError):
    """Raised when a YOLO segmentation dataset is unsafe to train."""


@dataclass(frozen=True, slots=True)
class SplitSummary:
    name: str
    image_count: int
    instance_count: int
    minimum_distance_mm: float | None
    maximum_distance_mm: float | None


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    root: Path
    class_names: tuple[str, ...]
    splits: tuple[SplitSummary, ...]

    @property
    def image_count(self) -> int:
        return sum(split.image_count for split in self.splits)

    @property
    def instance_count(self) -> int:
        return sum(split.instance_count for split in self.splits)


@dataclass(frozen=True, slots=True)
class _SplitFiles:
    name: str
    images: tuple[Path, ...]
    labels: tuple[Path, ...]


def validate_yolo_segmentation_dataset(
    config_path: Path,
    metadata_path: Path | None = None,
    *,
    require_distance_metadata: bool = True,
) -> DatasetSummary:
    """Validate polygon labels and paired laser distances before model training."""
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise DatasetValidationError(f"Dataset configuration not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise DatasetValidationError("Dataset configuration root must be a mapping")

    root = _resolve_root(config_path, raw.get("path"))
    class_names = _parse_class_names(raw.get("names"))
    split_files = tuple(
        _collect_split(root, split_name, raw.get(split_name), required=split_name != "test")
        for split_name in ("train", "val", "test")
        if raw.get(split_name) is not None or split_name != "test"
    )

    instances_by_split: dict[str, int] = {}
    all_images: dict[str, str] = {}
    for split in split_files:
        instance_count = 0
        for image_path, label_path in zip(split.images, split.labels, strict=True):
            relative_image = image_path.relative_to(root).as_posix()
            previous_split = all_images.get(relative_image)
            if previous_split is not None:
                raise DatasetValidationError(
                    f"Image appears in both '{previous_split}' and '{split.name}': {relative_image}"
                )
            all_images[relative_image] = split.name
            instance_count += _validate_label_file(label_path, len(class_names))
        instances_by_split[split.name] = instance_count

    metadata_path = root / "metadata.csv" if metadata_path is None else metadata_path.resolve()
    distances = _load_distance_metadata(metadata_path, root, all_images, require_distance_metadata)

    summaries = tuple(
        SplitSummary(
            name=split.name,
            image_count=len(split.images),
            instance_count=instances_by_split[split.name],
            minimum_distance_mm=_distance_bound(split, root, distances, min),
            maximum_distance_mm=_distance_bound(split, root, distances, max),
        )
        for split in split_files
    )
    return DatasetSummary(root=root, class_names=class_names, splits=summaries)


def _resolve_root(config_path: Path, raw_root: Any) -> Path:
    if not isinstance(raw_root, str) or not raw_root.strip():
        raise DatasetValidationError("Dataset configuration must define a non-empty 'path'")
    root = Path(raw_root)
    if not root.is_absolute():
        root = config_path.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise DatasetValidationError(f"Dataset root not found: {root}")
    return root


def _parse_class_names(raw_names: Any) -> tuple[str, ...]:
    if (
        isinstance(raw_names, list)
        and raw_names
        and all(isinstance(name, str) for name in raw_names)
    ):
        return tuple(raw_names)
    if isinstance(raw_names, dict) and raw_names:
        try:
            indexed_names = {int(index): str(name) for index, name in raw_names.items()}
        except (TypeError, ValueError) as error:
            raise DatasetValidationError("Class-name keys must be integer indices") from error
        expected = set(range(len(indexed_names)))
        if set(indexed_names) != expected:
            raise DatasetValidationError("Class-name indices must be contiguous and start at zero")
        return tuple(indexed_names[index] for index in range(len(indexed_names)))
    raise DatasetValidationError("Dataset configuration must define one or more class names")


def _collect_split(
    root: Path,
    split_name: str,
    raw_directory: Any,
    *,
    required: bool,
) -> _SplitFiles:
    if not isinstance(raw_directory, str) or not raw_directory.strip():
        if required:
            raise DatasetValidationError(f"Dataset configuration must define '{split_name}'")
        return _SplitFiles(split_name, (), ())
    image_directory = Path(raw_directory)
    if not image_directory.is_absolute():
        image_directory = root / image_directory
    image_directory = image_directory.resolve()
    if not image_directory.is_dir():
        raise DatasetValidationError(
            f"Image directory for '{split_name}' not found: {image_directory}"
        )

    images = tuple(
        sorted(
            path
            for path in image_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    )
    if required and not images:
        raise DatasetValidationError(f"Image split '{split_name}' is empty: {image_directory}")

    labels = tuple(_label_path_for_image(image, root) for image in images)
    missing = [path for path in labels if not path.is_file()]
    if missing:
        example = missing[0].relative_to(root) if missing[0].is_relative_to(root) else missing[0]
        raise DatasetValidationError(
            f"{len(missing)} image(s) have no label file; first missing label: {example}. "
            "Use an empty .txt file for an intentional background image."
        )
    return _SplitFiles(split_name, images, labels)


def _label_path_for_image(image_path: Path, root: Path) -> Path:
    relative = image_path.relative_to(root)
    parts = list(relative.parts)
    try:
        image_part_index = parts.index("images")
    except ValueError as error:
        raise DatasetValidationError(
            f"Image path must be below an 'images' directory: {relative}"
        ) from error
    parts[image_part_index] = "labels"
    return (root.joinpath(*parts)).with_suffix(".txt")


def _validate_label_file(label_path: Path, class_count: int) -> int:
    instance_count = 0
    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) < 7 or (len(tokens) - 1) % 2:
            raise DatasetValidationError(
                f"{label_path}:{line_number} must contain a class and at least three x/y points"
            )
        try:
            class_id = int(tokens[0])
            coordinates = tuple(float(token) for token in tokens[1:])
        except ValueError as error:
            raise DatasetValidationError(
                f"{label_path}:{line_number} contains a non-numeric value"
            ) from error
        if not 0 <= class_id < class_count:
            raise DatasetValidationError(
                f"{label_path}:{line_number} has class {class_id}, expected 0..{class_count - 1}"
            )
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coordinates):
            raise DatasetValidationError(
                f"{label_path}:{line_number} polygon coordinates must be finite and normalized"
            )
        if _polygon_area(coordinates) <= 1e-10:
            raise DatasetValidationError(f"{label_path}:{line_number} polygon has zero area")
        instance_count += 1
    return instance_count


def _polygon_area(coordinates: tuple[float, ...]) -> float:
    points = tuple(zip(coordinates[::2], coordinates[1::2], strict=True))
    twice_area = sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, (*points[1:], points[0]), strict=True)
    )
    return abs(twice_area) / 2.0


def _load_distance_metadata(
    metadata_path: Path,
    root: Path,
    images: dict[str, str],
    required: bool,
) -> dict[str, float]:
    if not metadata_path.is_file():
        if required:
            raise DatasetValidationError(
                f"Distance metadata not found: {metadata_path}. "
                "Use --skip-distance-audit only for a deliberate segmentation-only experiment."
            )
        return {}

    distances: dict[str, float] = {}
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as metadata_file:
        reader = csv.DictReader(metadata_file)
        if reader.fieldnames is None or not {"image", "distance_mm"}.issubset(reader.fieldnames):
            raise DatasetValidationError(
                "metadata.csv must contain 'image' and 'distance_mm' columns"
            )
        for line_number, row in enumerate(reader, start=2):
            image = Path(row["image"].strip()).as_posix()
            if not image or Path(image).is_absolute() or ".." in Path(image).parts:
                raise DatasetValidationError(
                    f"{metadata_path}:{line_number} image must be a safe dataset-relative path"
                )
            if image in distances:
                raise DatasetValidationError(
                    f"{metadata_path}:{line_number} duplicates image metadata for {image}"
                )
            try:
                distance_mm = float(row["distance_mm"])
            except (TypeError, ValueError) as error:
                raise DatasetValidationError(
                    f"{metadata_path}:{line_number} has an invalid distance_mm"
                ) from error
            if not math.isfinite(distance_mm) or distance_mm <= 0.0:
                raise DatasetValidationError(
                    f"{metadata_path}:{line_number} distance_mm must be finite and positive"
                )
            distances[image] = distance_mm

    missing = sorted(set(images) - set(distances))
    extra = sorted(set(distances) - set(images))
    if missing:
        raise DatasetValidationError(
            f"Distance metadata is missing {len(missing)} image(s); first: {missing[0]}"
        )
    if extra:
        raise DatasetValidationError(
            f"Distance metadata references {len(extra)} unknown image(s); first: {extra[0]}"
        )
    return distances


def _distance_bound(
    split: _SplitFiles,
    root: Path,
    distances: dict[str, float],
    operation: Any,
) -> float | None:
    values = [distances[image.relative_to(root).as_posix()] for image in split.images if distances]
    return operation(values) if values else None
