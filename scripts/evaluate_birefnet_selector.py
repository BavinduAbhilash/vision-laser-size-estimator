from __future__ import annotations

import argparse
import hashlib
import json
import runpy
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

_FIT_SCRIPT = runpy.run_path(str(Path(__file__).with_name("fit_birefnet_selector.py")))
_dataset = cast(
    Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]],
    _FIT_SCRIPT["_dataset"],
)
_summary = cast(Callable[[np.ndarray], dict[str, float]], _FIT_SCRIPT["_summary"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen proposal selector without refitting it"
    )
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--expected-selector-sha256", required=True)
    parser.add_argument(
        "--decision-threshold",
        type=float,
        help="Frozen predicted-IoU advantage threshold; defaults to the artifact value",
    )
    parser.add_argument(
        "--minimum-candidate-agreement",
        type=float,
        default=0.0,
        help="Require this mask IoU between the current and candidate proposals",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _candidate_choices(
    predictions: np.ndarray,
    features: np.ndarray,
    feature_names: Sequence[str],
    *,
    decision_threshold: float,
    minimum_candidate_agreement: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 <= minimum_candidate_agreement <= 1.0:
        raise ValueError("Minimum candidate agreement must be inside [0, 1]")
    agreement_name = "candidate_current_candidate_iou"
    if agreement_name not in feature_names:
        raise ValueError("Selector features do not contain candidate agreement")
    agreements = features[:, feature_names.index(agreement_name)]
    choices = (predictions > decision_threshold) & (agreements >= minimum_candidate_agreement)
    return choices, agreements


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import joblib
    except ImportError as error:
        raise RuntimeError("Install joblib to evaluate the frozen selector") from error
    actual_hash = hashlib.sha256(args.selector.read_bytes()).hexdigest()
    if actual_hash != args.expected_selector_sha256:
        raise ValueError(
            f"Selector SHA-256 mismatch: {actual_hash} != {args.expected_selector_sha256}"
        )
    artifact = joblib.load(args.selector)
    features, current_ious, candidate_ious, feature_names, images = _dataset(
        args.candidate_report,
        args.baseline_report,
    )
    if feature_names != artifact["feature_names"]:
        raise ValueError("Frozen selector and evaluation feature schemas differ")
    predictions = np.asarray(artifact["estimator"].predict(features), dtype=np.float64)
    threshold = (
        float(artifact["decision_threshold"])
        if args.decision_threshold is None
        else float(args.decision_threshold)
    )
    use_candidate, agreements = _candidate_choices(
        predictions,
        features,
        feature_names,
        decision_threshold=threshold,
        minimum_candidate_agreement=args.minimum_candidate_agreement,
    )
    selected_ious = np.where(use_candidate, candidate_ious, current_ious)
    current_summary = _summary(current_ious)
    selected_summary = {
        **_summary(selected_ious),
        "candidate_rate": float(use_candidate.mean()),
    }
    accepted = (
        selected_summary["mean_iou"] > current_summary["mean_iou"]
        and selected_summary["iou50_rate"] >= current_summary["iou50_rate"]
    )
    report = {
        "selector": str(args.selector.resolve()),
        "selector_sha256": actual_hash,
        "selected_model": artifact["selected_model"],
        "decision_threshold": threshold,
        "minimum_candidate_agreement": args.minimum_candidate_agreement,
        "candidate_report": str(args.candidate_report.resolve()),
        "baseline_report": str(args.baseline_report.resolve()),
        "sample_size": len(images),
        "current": current_summary,
        "candidate": _summary(candidate_ious),
        "oracle": _summary(np.maximum(current_ious, candidate_ious)),
        "selected": selected_summary,
        "accepted": accepted,
        "images": [
            {
                "image": image,
                "predicted_iou_delta": float(prediction),
                "candidate_agreement": float(agreement),
                "candidate_selected": bool(selected),
                "current_iou": float(current_iou),
                "candidate_iou": float(candidate_iou),
                "selected_iou": float(selected_iou),
            }
            for (
                image,
                prediction,
                agreement,
                selected,
                current_iou,
                candidate_iou,
                selected_iou,
            ) in zip(
                images,
                predictions,
                agreements,
                use_candidate,
                current_ious,
                candidate_ious,
                selected_ious,
                strict=True,
            )
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate(args)
    print(f"Current proposal: {report['current']}")
    print(f"Frozen selector: {report['selected']}")
    print(f"Accepted: {report['accepted']}")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
