from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from size_estimator.domain.models import CameraIntrinsics, UInt8Image
from size_estimator.geometry.projection import (
    mask_area_to_mm2,
    pixel_height_to_mm,
    pixel_width_to_mm,
)
from size_estimator.vision.mask_processing import mask_bounding_box


class EmptyMaskError(ValueError):
    """Raised when object dimensions are requested for an empty mask."""


@dataclass(frozen=True, slots=True)
class MaskMeasurement:
    pixel_width: int
    pixel_height: int
    pixel_count: int
    width_mm: float
    height_mm: float
    area_mm2: float


def measure_mask(
    mask: UInt8Image,
    distance_mm: float,
    intrinsics: CameraIntrinsics,
) -> MaskMeasurement:
    bounds = mask_bounding_box(mask)
    if bounds is None:
        raise EmptyMaskError("Cannot measure an empty segmentation mask")
    _, _, pixel_width, pixel_height = bounds
    pixel_count = int(np.count_nonzero(mask))
    return MaskMeasurement(
        pixel_width=pixel_width,
        pixel_height=pixel_height,
        pixel_count=pixel_count,
        width_mm=pixel_width_to_mm(pixel_width, distance_mm, intrinsics.fx),
        height_mm=pixel_height_to_mm(pixel_height, distance_mm, intrinsics.fy),
        area_mm2=mask_area_to_mm2(pixel_count, distance_mm, intrinsics.fx, intrinsics.fy),
    )
