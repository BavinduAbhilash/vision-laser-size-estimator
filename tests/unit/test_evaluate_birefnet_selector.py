from __future__ import annotations

import runpy
from pathlib import Path


def test_evaluator_loads_without_refitting_a_model() -> None:
    namespace = runpy.run_path(
        str(Path(__file__).parents[2] / "scripts" / "evaluate_birefnet_selector.py")
    )

    assert "evaluate" in namespace
    assert "fit" not in namespace
