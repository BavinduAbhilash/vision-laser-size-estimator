from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a fitted StandardScaler+Ridge candidate selector as portable JSON"
    )
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--expected-selector-sha256", required=True)
    parser.add_argument("--decision-threshold", type=float, default=0.0)
    parser.add_argument("--minimum-candidate-agreement", type=float, default=0.55)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _portable_artifact(
    artifact: dict[str, Any],
    *,
    source_selector_sha256: str,
    decision_threshold: float,
    minimum_candidate_agreement: float,
) -> dict[str, Any]:
    estimator = artifact.get("estimator")
    steps = getattr(estimator, "named_steps", {})
    scaler = steps.get("standardscaler")
    ridge = steps.get("ridge")
    if scaler is None or ridge is None:
        raise ValueError("Portable export requires a StandardScaler+Ridge pipeline")
    feature_names = artifact.get("feature_names")
    if not isinstance(feature_names, list) or not all(
        isinstance(name, str) for name in feature_names
    ):
        raise ValueError("Selector feature names are invalid")
    mean = np.asarray(getattr(scaler, "mean_", None), dtype=np.float64)
    scale = np.asarray(getattr(scaler, "scale_", None), dtype=np.float64)
    coefficients = np.asarray(getattr(ridge, "coef_", None), dtype=np.float64)
    expected_shape = (len(feature_names),)
    if mean.shape != expected_shape or scale.shape != expected_shape:
        raise ValueError("Scaler parameters do not match the selector features")
    if coefficients.shape != expected_shape:
        raise ValueError("Ridge coefficients do not match the selector features")
    if not 0.0 <= minimum_candidate_agreement <= 1.0:
        raise ValueError("Minimum candidate agreement must be inside [0, 1]")
    return {
        "schema_version": 1,
        "estimator": "standard-scaler-ridge",
        "source_selector_sha256": source_selector_sha256,
        "selected_model": artifact.get("selected_model"),
        "feature_names": feature_names,
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "ridge_coefficients": coefficients.tolist(),
        "ridge_intercept": float(ridge.intercept_),
        "decision_threshold": decision_threshold,
        "minimum_candidate_agreement": minimum_candidate_agreement,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import joblib
    except ImportError as error:
        raise RuntimeError("Install the research dependencies to export a selector") from error
    actual_hash = hashlib.sha256(args.selector.read_bytes()).hexdigest()
    if actual_hash != args.expected_selector_sha256:
        raise ValueError(
            f"Selector SHA-256 mismatch: {actual_hash} != {args.expected_selector_sha256}"
        )
    artifact = joblib.load(args.selector)
    portable = _portable_artifact(
        artifact,
        source_selector_sha256=actual_hash,
        decision_threshold=args.decision_threshold,
        minimum_candidate_agreement=args.minimum_candidate_agreement,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(portable, indent=2), encoding="utf-8")
    print(f"Portable selector: {args.output.resolve()}")
    print(f"Features: {len(portable['feature_names'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
