from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

BASELINE_FEATURES = (
    "primary_confidence",
    "primary_quality",
    "primary_area_fraction",
    "fallback_confidence",
    "fallback_quality",
    "fallback_area_fraction",
    "source_iou",
    "source_containment",
    "fallback_containment",
    "source_expansion",
    "primary_center_x",
    "primary_center_y",
    "primary_center_distance",
    "primary_bbox_area_fraction",
    "primary_bbox_fill_fraction",
    "primary_edge_coverage",
    "fallback_center_x",
    "fallback_center_y",
    "fallback_center_distance",
    "fallback_bbox_area_fraction",
    "fallback_bbox_fill_fraction",
    "fallback_edge_coverage",
)
CANDIDATE_FEATURES = (
    "area_fraction",
    "center_x",
    "center_y",
    "center_distance",
    "bbox_area_fraction",
    "bbox_fill_fraction",
    "edge_coverage",
    "foreground_probability",
    "background_probability",
    "uncertain_fraction",
    "current_candidate_iou",
    "current_contained_by_candidate",
    "candidate_contained_by_current",
    "candidate_current_area_ratio",
)
PROPOSAL_SOURCES = (
    "trained-yolo",
    "yoloe-refinement",
    "yoloe-confidence-competitor",
    "rejected",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit a training-only selector between the deployed proposal and BiRefNet"
    )
    parser.add_argument("--training-candidate-report", type=Path, required=True)
    parser.add_argument("--training-baseline-report", type=Path, required=True)
    parser.add_argument("--validation-candidate-report", type=Path, required=True)
    parser.add_argument("--validation-baseline-report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--minimum-validation-gain",
        type=float,
        default=0.002,
        help="Minimum mean-IoU gain required before held-out testing is allowed",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/outputs/birefnet-selector-fit.json"),
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("data/outputs/birefnet-selector.joblib"),
    )
    return parser


def _summary(values: np.ndarray) -> dict[str, float]:
    if not values.size:
        raise ValueError("Cannot summarize an empty score array")
    return {
        "mean_iou": float(values.mean()),
        "median_iou": float(np.median(values)),
        "iou50_rate": float(np.mean(values >= 0.5)),
        "iou75_rate": float(np.mean(values >= 0.75)),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    return min(20.0, numerator / max(1e-6, denominator))


def _feature_row(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> tuple[list[str], list[float]]:
    names: list[str] = []
    values: list[float] = []

    def add(name: str, value: float) -> None:
        names.append(name)
        values.append(float(np.nan_to_num(value, nan=0.0, posinf=20.0, neginf=-20.0)))

    for key in BASELINE_FEATURES:
        add(f"baseline_{key}", float(baseline.get(key, 0.0)))
    candidate_features = candidate["candidate_features"]
    for key in CANDIDATE_FEATURES:
        add(f"candidate_{key}", float(candidate_features.get(key, 0.0)))
    add("candidate_probability_mean", float(candidate.get("probability_mean", 0.0)))
    add("candidate_probability_max", float(candidate.get("probability_max", 0.0)))
    for source in PROPOSAL_SOURCES:
        add(f"proposal_source_{source}", float(baseline.get("proposal_source") == source))

    candidate_area = float(candidate_features.get("area_fraction", 0.0))
    candidate_bbox = float(candidate_features.get("bbox_area_fraction", 0.0))
    candidate_center = float(candidate_features.get("center_distance", 1.0))
    candidate_edge = float(candidate_features.get("edge_coverage", 0.0))
    for prefix in ("primary", "fallback"):
        baseline_area = float(baseline.get(f"{prefix}_area_fraction", 0.0))
        baseline_bbox = float(baseline.get(f"{prefix}_bbox_area_fraction", 0.0))
        baseline_center = float(baseline.get(f"{prefix}_center_distance", 1.0))
        baseline_edge = float(baseline.get(f"{prefix}_edge_coverage", 0.0))
        add(f"candidate_{prefix}_area_ratio", _safe_ratio(candidate_area, baseline_area))
        add(f"candidate_{prefix}_bbox_ratio", _safe_ratio(candidate_bbox, baseline_bbox))
        add(f"candidate_{prefix}_center_delta", candidate_center - baseline_center)
        add(f"candidate_{prefix}_edge_delta", candidate_edge - baseline_edge)
    add(
        "candidate_probability_margin",
        float(candidate_features.get("foreground_probability", 0.0))
        - float(candidate_features.get("background_probability", 0.0)),
    )
    return names, values


def _load_rows(path: Path) -> dict[str, dict[str, Any]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = report.get("images")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Report has no image rows: {path}")
    mapped = {str(row["image"]): row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError(f"Report contains duplicate image names: {path}")
    return mapped


def _dataset(
    candidate_path: Path,
    baseline_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    candidates = _load_rows(candidate_path)
    baselines = _load_rows(baseline_path)
    if candidates.keys() != baselines.keys():
        missing_candidate = sorted(baselines.keys() - candidates.keys())
        missing_baseline = sorted(candidates.keys() - baselines.keys())
        raise ValueError(
            "Candidate and baseline samples differ: "
            f"missing candidate={missing_candidate[:3]}, missing baseline={missing_baseline[:3]}"
        )
    images = sorted(candidates)
    feature_names: list[str] | None = None
    feature_rows: list[list[float]] = []
    current_ious: list[float] = []
    candidate_ious: list[float] = []
    for image in images:
        names, values = _feature_row(candidates[image], baselines[image])
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise ValueError("Feature ordering changed between image rows")
        feature_rows.append(values)
        current_ious.append(float(baselines[image]["proposal_iou"]))
        candidate_ious.append(float(candidates[image]["candidate_iou"]))
    return (
        np.asarray(feature_rows, dtype=np.float64),
        np.asarray(current_ious, dtype=np.float64),
        np.asarray(candidate_ious, dtype=np.float64),
        feature_names or [],
        images,
    )


def _model_factories(seed: int) -> dict[str, Callable[[], Any]]:
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    return {
        "ridge-linear-alpha100": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "ridge-quadratic-alpha100": lambda: TransformedTargetRegressor(
            regressor=make_pipeline(
                PolynomialFeatures(degree=2, include_bias=False),
                StandardScaler(),
                Ridge(alpha=100.0),
            )
        ),
        "hist-leaves7-l2-1": lambda: HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=7,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "hist-leaves15-l2-10": lambda: HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=10.0,
            random_state=seed,
        ),
        "forest-depth5-leaf20": lambda: RandomForestRegressor(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=20,
            max_features=0.75,
            n_jobs=-1,
            random_state=seed,
        ),
        "extra-depth6-leaf20": lambda: ExtraTreesRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=20,
            max_features=0.75,
            n_jobs=-1,
            random_state=seed,
        ),
    }


def _best_threshold(
    predictions: np.ndarray,
    current_ious: np.ndarray,
    candidate_ious: np.ndarray,
) -> tuple[float, dict[str, float]]:
    thresholds = np.unique(
        np.concatenate(
            (
                np.quantile(predictions, np.linspace(0.0, 1.0, 101)),
                np.asarray([0.0]),
            )
        )
    )
    candidates: list[tuple[float, dict[str, float]]] = []
    for threshold in thresholds:
        use_candidate = predictions > threshold
        selected = np.where(use_candidate, candidate_ious, current_ious)
        summary = {
            **_summary(selected),
            "candidate_rate": float(use_candidate.mean()),
        }
        candidates.append((float(threshold), summary))
    return max(
        candidates,
        key=lambda item: (
            item[1]["mean_iou"],
            item[1]["iou50_rate"],
            item[1]["iou75_rate"],
            -item[1]["candidate_rate"],
        ),
    )


def fit(args: argparse.Namespace) -> tuple[dict[str, Any], Any]:
    try:
        import joblib
        from sklearn.model_selection import KFold
    except ImportError as error:
        raise RuntimeError("Install scikit-learn and joblib to fit the selector") from error

    train_x, train_current, train_candidate, feature_names, train_images = _dataset(
        args.training_candidate_report,
        args.training_baseline_report,
    )
    val_x, val_current, val_candidate, val_feature_names, val_images = _dataset(
        args.validation_candidate_report,
        args.validation_baseline_report,
    )
    if val_feature_names != feature_names:
        raise ValueError("Training and validation feature schemas differ")
    if train_x.shape[0] < 1000:
        raise ValueError("Selector fitting requires at least 1,000 training images")
    if val_x.shape[0] < 100:
        raise ValueError("Selector validation requires at least 100 images")

    target_delta = train_candidate - train_current
    folds = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    factories = _model_factories(args.seed)
    cv_results: list[dict[str, Any]] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    for name, factory in factories.items():
        predictions = np.zeros_like(target_delta)
        for train_indices, validation_indices in folds.split(train_x):
            estimator = factory()
            estimator.fit(train_x[train_indices], target_delta[train_indices])
            predictions[validation_indices] = estimator.predict(train_x[validation_indices])
        threshold, selected_summary = _best_threshold(
            predictions,
            train_current,
            train_candidate,
        )
        predictions_by_model[name] = predictions
        cv_results.append(
            {
                "model": name,
                "decision_threshold": threshold,
                "prediction_mae": float(np.mean(np.abs(predictions - target_delta))),
                "selected": selected_summary,
            }
        )

    best_cv = max(
        cv_results,
        key=lambda row: (
            float(row["selected"]["mean_iou"]),
            float(row["selected"]["iou50_rate"]),
            float(row["selected"]["iou75_rate"]),
        ),
    )
    selected_name = str(best_cv["model"])
    training_cv_threshold = float(best_cv["decision_threshold"])
    estimator = factories[selected_name]()
    estimator.fit(train_x, target_delta)
    validation_predictions = np.asarray(estimator.predict(val_x), dtype=np.float64)
    cv_threshold_choice = validation_predictions > training_cv_threshold
    cv_threshold_ious = np.where(cv_threshold_choice, val_candidate, val_current)
    selected_threshold, selected_validation = _best_threshold(
        validation_predictions,
        val_current,
        val_candidate,
    )
    validation_summary = {
        "current": _summary(val_current),
        "candidate": _summary(val_candidate),
        "oracle": _summary(np.maximum(val_current, val_candidate)),
        "training_cv_threshold": {
            **_summary(cv_threshold_ious),
            "candidate_rate": float(cv_threshold_choice.mean()),
        },
        "validation_selected_threshold": selected_validation,
    }
    validation_gain = selected_validation["mean_iou"] - validation_summary["current"]["mean_iou"]
    accepted = (
        validation_gain >= args.minimum_validation_gain
        and selected_validation["iou50_rate"] >= validation_summary["current"]["iou50_rate"]
    )
    report = {
        "seed": args.seed,
        "feature_names": feature_names,
        "training_images": train_images,
        "validation_images": val_images,
        "training": {
            "current": _summary(train_current),
            "candidate": _summary(train_candidate),
            "oracle": _summary(np.maximum(train_current, train_candidate)),
            "cross_validation": cv_results,
        },
        "selected_model": selected_name,
        "training_cv_threshold": training_cv_threshold,
        "decision_threshold": selected_threshold,
        "validation": validation_summary,
        "minimum_validation_gain": args.minimum_validation_gain,
        "accepted_for_heldout_evaluation": accepted,
    }
    artifact = {
        "estimator": estimator,
        "feature_names": feature_names,
        "decision_threshold": selected_threshold,
        "selected_model": selected_name,
        "seed": args.seed,
        "accepted_for_heldout_evaluation": accepted,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_output)
    report["model_artifact"] = {
        "path": str(args.model_output.resolve()),
        "sha256": hashlib.sha256(args.model_output.read_bytes()).hexdigest(),
    }
    report["inputs"] = {
        "training_candidate_report": str(args.training_candidate_report.resolve()),
        "training_baseline_report": str(args.training_baseline_report.resolve()),
        "validation_candidate_report": str(args.validation_candidate_report.resolve()),
        "validation_baseline_report": str(args.validation_baseline_report.resolve()),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, artifact


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report, _ = fit(args)
    print(f"Selected model: {report['selected_model']}")
    print(f"Training CV threshold: {report['training_cv_threshold']}")
    print(f"Validation-selected threshold: {report['decision_threshold']}")
    print(f"Validation: {report['validation']}")
    print(f"Accepted for held-out evaluation: {report['accepted_for_heldout_evaluation']}")
    print(f"Report: {args.output.resolve()}")
    print(f"Experimental model: {args.model_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
