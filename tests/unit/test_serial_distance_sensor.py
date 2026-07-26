from __future__ import annotations

import pytest

from size_estimator.acquisition.distance_sensor import MedianDistanceFilter
from size_estimator.acquisition.serial_distance_sensor import parse_distance_line


@pytest.mark.parametrize(
    "line",
    ["", "523.4", "DIST:523.4", "DIST_MM:", "DIST_MM:nan", "DIST_MM:12mm"],
)
def test_malformed_distance_lines_are_rejected(line: str) -> None:
    assert parse_distance_line(line) is None


def test_valid_distance_line_is_parsed() -> None:
    assert parse_distance_line("DIST_MM:523.4\r\n") == pytest.approx(523.4)


def test_median_filter_rejects_single_outlier() -> None:
    distance_filter = MedianDistanceFilter(window_size=5)
    readings = [distance_filter.add(value) for value in (500.0, 502.0, 1500.0, 498.0, 501.0)]
    assert readings[-1] == pytest.approx(501.0)
    assert distance_filter.sample_count == 5
