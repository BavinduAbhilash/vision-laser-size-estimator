from __future__ import annotations

import cv2
import numpy as np

from size_estimator.domain.models import UInt8Image


def clean_binary_mask(
    mask: UInt8Image,
    kernel_size: int,
    opening_iterations: int,
    closing_iterations: int,
) -> UInt8Image:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if opening_iterations:
        binary = np.asarray(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=opening_iterations),
            dtype=np.uint8,
        )
    if closing_iterations:
        binary = np.asarray(
            cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=closing_iterations),
            dtype=np.uint8,
        )
    return np.asarray(binary, dtype=np.uint8)


def largest_component(mask: UInt8Image) -> UInt8Image:
    binary = np.where(mask > 0, 1, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(areas))
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def mask_bounding_box(mask: UInt8Image) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(np.where(mask > 0, 255, 0).astype(np.uint8))
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return int(x), int(y), int(width), int(height)
