from __future__ import annotations

import argparse
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

_SCRIPT = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "train_segmentation.py"))
build_parser = cast(Callable[[], argparse.ArgumentParser], _SCRIPT["build_parser"])


def test_fine_tune_optimizer_controls_are_exposed() -> None:
    args = build_parser().parse_args(
        [
            "--optimizer",
            "MuSGD",
            "--learning-rate",
            "0.0001",
            "--final-learning-rate-factor",
            "0.5",
            "--warmup-epochs",
            "0",
            "--close-mosaic",
            "6",
        ]
    )

    assert args.optimizer == "MuSGD"
    assert args.learning_rate == pytest.approx(0.0001)
    assert args.final_learning_rate_factor == pytest.approx(0.5)
    assert args.warmup_epochs == 0.0
    assert args.close_mosaic == 6
