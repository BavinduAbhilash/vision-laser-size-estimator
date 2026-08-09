from __future__ import annotations

import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_box_refinement.py"))
_mask_bbox = cast(Callable[[np.ndarray, float], list[float] | None], _SCRIPT["_mask_bbox"])


def test_mask_bbox_applies_fractional_padding_and_clamps_to_frame() -> None:
    mask = np.zeros((100, 200), dtype=bool)
    mask[2:81, 3:91] = True

    assert _mask_bbox(mask, 0.0) == [3.0, 2.0, 90.0, 80.0]
    assert _mask_bbox(mask, 0.1) == [0.0, 0.0, 99.0, 88.0]


def test_mask_bbox_returns_none_for_empty_mask() -> None:
    assert _mask_bbox(np.zeros((20, 30), dtype=bool), 0.05) is None
