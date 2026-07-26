from __future__ import annotations

import cv2
import numpy as np

from size_estimator.domain.models import UInt8Image


def resize_binary_mask(mask: UInt8Image, width: int, height: int) -> UInt8Image:
    resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.where(resized > 0, 255, 0).astype(np.uint8)
