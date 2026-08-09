from __future__ import annotations

import numpy as np
import pytest

from size_estimator.vision.mask_selection import mask_quality_score, select_mask


def test_salient_policy_rejects_full_frame_background_for_central_object() -> None:
    masks = np.zeros((2, 100, 100), dtype=np.float32)
    masks[0, :, :] = 1.0
    masks[1, 25:80, 30:75] = 1.0
    confidences = np.asarray([0.99, 0.96], dtype=np.float32)

    selected = select_mask(masks, confidences, 0.8, "salient")

    assert selected is not None
    assert selected.index == 1
    assert selected.area_fraction == pytest.approx(0.2475)
    assert selected.quality_score > 0.8


def test_mask_quality_penalizes_backgrounds_and_tiny_fragments() -> None:
    background = np.ones((100, 100), dtype=bool)
    foreground = np.zeros((100, 100), dtype=bool)
    foreground[20:80, 25:75] = True
    fragment = np.zeros((100, 100), dtype=bool)
    fragment[48:51, 48:51] = True

    foreground_score = mask_quality_score(foreground, 0.95)

    assert foreground_score > mask_quality_score(background, 0.99)
    assert foreground_score > mask_quality_score(fragment, 0.99)


def test_geometry_quality_is_independent_from_model_confidence() -> None:
    foreground = np.zeros((100, 100), dtype=bool)
    foreground[20:80, 25:75] = True

    assert mask_quality_score(foreground, 0.15) == pytest.approx(
        mask_quality_score(foreground, 0.95)
    )


def test_select_mask_validates_candidate_count() -> None:
    with pytest.raises(ValueError, match="same candidates"):
        select_mask(
            np.zeros((2, 10, 10), dtype=np.float32),
            np.asarray([0.9], dtype=np.float32),
            0.5,
            "largest",
        )
