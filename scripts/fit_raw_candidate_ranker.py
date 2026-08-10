from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NUMERIC_FEATURES = (
    "confidence",
    "quality",
    "area_fraction",
    "confidence_rank",
    "quality_rank",
    "area_rank",
    "source_candidate_count",
    "other_candidate_count",
    "relative_confidence",
    "relative_quality",
    "relative_area",
    "cross_source_iou",
    "cross_source_containment",
    "cross_source_reverse_containment",
    "cross_source_area_ratio",
    "cross_source_confidence",
    "cross_source_quality",
    "current_proposal_iou",
    "current_proposal_containment",
    "current_proposal_reverse_containment",
    "current_proposal_area_ratio",
    "is_current_proposal",
    "center_x",
    "center_y",
    "center_distance",
    "bbox_area_fraction",
    "bbox_fill_fraction",
    "edge_coverage",
    "bbox_aspect_ratio",
    "compactness",
    "perimeter_fraction",
    "clip_crop_full_similarity",
    "clip_isolated_full_similarity",
    "clip_crop_isolated_similarity",
    "clip_crop_main_subject_similarity",
    "clip_isolated_main_subject_similarity",
    "clip_crop_foreground_similarity",
    "clip_isolated_foreground_similarity",
    "clip_crop_background_similarity",
    "clip_isolated_background_similarity",
    "clip_crop_secondary_similarity",
    "clip_isolated_secondary_similarity",
    "clip_crop_fragment_similarity",
    "clip_isolated_fragment_similarity",
    "clip_crop_main_subject_probability",
    "clip_isolated_main_subject_probability",
    "clip_crop_main_subject_margin",
    "clip_isolated_main_subject_margin",
    "saliency_iou",
    "saliency_candidate_containment",
    "saliency_reverse_containment",
    "saliency_area_ratio",
    "saliency_probability_mean",
    "saliency_probability_contrast",
)
SOURCES = ("trained-yolo", "yoloe-refinement")


@dataclass(frozen=True, slots=True)
class CandidateDataset:
    features: np.ndarray
    target_ious: np.ndarray
    image_names: list[str]
    offsets: np.ndarray
    current_ious: np.ndarray
    sample_weights: np.ndarray
    feature_names: list[str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit an image-grouped ranker over every raw YOLO and YOLOE mask"
    )
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--minimum-validation-gain", type=float, default=0.002)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/outputs/raw-candidate-ranker-fit.json"),
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("data/outputs/raw-candidate-ranker.joblib"),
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


def _candidate_feature_row(candidate: Mapping[str, Any]) -> tuple[list[str], list[float]]:
    names = [f"candidate_{name}" for name in NUMERIC_FEATURES]
    values = [
        float(
            np.nan_to_num(
                float(candidate.get(name, 0.0)),
                nan=0.0,
                posinf=20.0,
                neginf=-20.0,
            )
        )
        for name in NUMERIC_FEATURES
    ]
    for source in SOURCES:
        names.append(f"source_{source}")
        values.append(float(candidate.get("source") == source))
    return names, values


def _load_dataset(path: Path) -> CandidateDataset:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("raw_candidates_recorded"):
        raise ValueError(f"Report does not contain raw candidate features: {path}")
    image_rows = report.get("images")
    if not isinstance(image_rows, list) or not image_rows:
        raise ValueError(f"Report has no image rows: {path}")
    feature_names: list[str] | None = None
    feature_rows: list[list[float]] = []
    target_ious: list[float] = []
    sample_weights: list[float] = []
    image_names: list[str] = []
    current_ious: list[float] = []
    offsets = [0]
    for image_row in image_rows:
        image_names.append(str(image_row["image"]))
        current_ious.append(float(image_row["proposal_iou"]))
        candidates = image_row.get("raw_candidates", [])
        group_weight = 1.0 / max(1, len(candidates))
        for candidate in candidates:
            names, values = _candidate_feature_row(candidate)
            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                raise ValueError("Raw candidate feature ordering changed between rows")
            feature_rows.append(values)
            target_ious.append(float(candidate["target_iou"]))
            sample_weights.append(group_weight)
        offsets.append(len(feature_rows))
    if not feature_rows:
        raise ValueError(f"Report contains no raw candidates: {path}")
    weights = np.asarray(sample_weights, dtype=np.float64)
    weights *= len(weights) / weights.sum()
    return CandidateDataset(
        features=np.asarray(feature_rows, dtype=np.float64),
        target_ious=np.asarray(target_ious, dtype=np.float64),
        image_names=image_names,
        offsets=np.asarray(offsets, dtype=np.int64),
        current_ious=np.asarray(current_ious, dtype=np.float64),
        sample_weights=weights,
        feature_names=feature_names or [],
    )


def _row_indices(dataset: CandidateDataset, image_indices: np.ndarray) -> np.ndarray:
    groups = [
        np.arange(dataset.offsets[index], dataset.offsets[index + 1], dtype=np.int64)
        for index in image_indices
    ]
    nonempty = [group for group in groups if group.size]
    return np.concatenate(nonempty) if nonempty else np.empty((0,), dtype=np.int64)


def _selection_outcomes(
    dataset: CandidateDataset,
    predictions: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    selected_ious: list[float] = []
    decisions: list[dict[str, Any]] = []
    replacements = 0
    for image_index, image in enumerate(dataset.image_names):
        start = int(dataset.offsets[image_index])
        end = int(dataset.offsets[image_index + 1])
        current_iou = float(dataset.current_ious[image_index])
        if start == end:
            selected_ious.append(current_iou)
            decisions.append(
                {
                    "image": image,
                    "candidate_selected": False,
                    "predicted_advantage": 0.0,
                    "current_iou": current_iou,
                    "candidate_iou": 0.0,
                    "selected_iou": current_iou,
                }
            )
            continue
        group_predictions = predictions[start:end]
        group_targets = dataset.target_ious[start:end]
        group_features = dataset.features[start:end]
        best_local = int(np.argmax(group_predictions))
        proposal_column = dataset.feature_names.index("candidate_current_proposal_iou")
        current_local = int(np.argmax(group_features[:, proposal_column]))
        advantage = float(group_predictions[best_local] - group_predictions[current_local])
        replace = best_local != current_local and advantage > threshold
        candidate_iou = float(group_targets[best_local])
        selected_iou = candidate_iou if replace else current_iou
        selected_ious.append(selected_iou)
        replacements += int(replace)
        decisions.append(
            {
                "image": image,
                "candidate_selected": replace,
                "predicted_advantage": advantage,
                "current_iou": current_iou,
                "candidate_iou": candidate_iou,
                "selected_iou": selected_iou,
            }
        )
    return (
        np.asarray(selected_ious, dtype=np.float64),
        replacements / len(dataset.image_names),
        decisions,
    )


def _best_threshold(
    dataset: CandidateDataset,
    predictions: np.ndarray,
) -> tuple[float, dict[str, float]]:
    advantages: list[float] = []
    for image_index in range(len(dataset.image_names)):
        start = int(dataset.offsets[image_index])
        end = int(dataset.offsets[image_index + 1])
        if start == end:
            continue
        group_predictions = predictions[start:end]
        group_features = dataset.features[start:end]
        proposal_column = dataset.feature_names.index("candidate_current_proposal_iou")
        best_local = int(np.argmax(group_predictions))
        current_local = int(np.argmax(group_features[:, proposal_column]))
        if best_local != current_local:
            advantages.append(
                float(group_predictions[best_local] - group_predictions[current_local])
            )
    threshold_values = np.asarray(advantages or [0.0], dtype=np.float64)
    thresholds = np.unique(
        np.concatenate(
            (np.quantile(threshold_values, np.linspace(0.0, 1.0, 101)), np.asarray([0.0]))
        )
    )
    candidates: list[tuple[float, dict[str, float]]] = []
    for threshold in thresholds:
        outcomes, replacement_rate, _ = _selection_outcomes(dataset, predictions, float(threshold))
        candidates.append(
            (
                float(threshold),
                {**_summary(outcomes), "replacement_rate": replacement_rate},
            )
        )
    return max(
        candidates,
        key=lambda item: (
            item[1]["mean_iou"],
            item[1]["iou50_rate"],
            item[1]["iou75_rate"],
            -item[1]["replacement_rate"],
        ),
    )


def _model_factories(seed: int) -> dict[str, Callable[[], Any]]:
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )

    return {
        "hist-leaves15-l2-1": lambda: HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "hist-leaves31-l2-10": lambda: HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            l2_regularization=10.0,
            random_state=seed,
        ),
        "forest-depth8-leaf20": lambda: RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=20,
            max_features=0.8,
            n_jobs=-1,
            random_state=seed,
        ),
        "extra-depth10-leaf20": lambda: ExtraTreesRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=20,
            max_features=0.8,
            n_jobs=-1,
            random_state=seed,
        ),
    }


def fit(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        import joblib
        from sklearn.model_selection import KFold
    except ImportError as error:
        raise RuntimeError(
            "Install scikit-learn and joblib to fit the raw candidate ranker"
        ) from error
    training = _load_dataset(args.training_report)
    validation = _load_dataset(args.validation_report)
    if len(training.image_names) < 1000:
        raise ValueError("Raw candidate ranker fitting requires at least 1,000 training images")
    if len(validation.image_names) < 100:
        raise ValueError("Raw candidate ranker validation requires at least 100 images")
    if training.feature_names != validation.feature_names:
        raise ValueError("Training and validation candidate feature schemas differ")

    folds = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    factories = _model_factories(args.seed)
    cv_results: list[dict[str, Any]] = []
    for name, factory in factories.items():
        predictions = np.zeros_like(training.target_ious)
        for train_images, heldout_images in folds.split(training.image_names):
            train_rows = _row_indices(training, train_images)
            heldout_rows = _row_indices(training, heldout_images)
            estimator = factory()
            estimator.fit(
                training.features[train_rows],
                training.target_ious[train_rows],
                sample_weight=training.sample_weights[train_rows],
            )
            predictions[heldout_rows] = estimator.predict(training.features[heldout_rows])
        threshold, selected = _best_threshold(training, predictions)
        cv_results.append(
            {
                "model": name,
                "decision_threshold": threshold,
                "prediction_mae": float(np.mean(np.abs(predictions - training.target_ious))),
                "selected": selected,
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
    selected_model = str(best_cv["model"])
    training_cv_threshold = float(best_cv["decision_threshold"])
    estimator = factories[selected_model]()
    estimator.fit(
        training.features,
        training.target_ious,
        sample_weight=training.sample_weights,
    )
    validation_predictions = np.asarray(
        estimator.predict(validation.features),
        dtype=np.float64,
    )
    cv_threshold_outcomes, cv_replacement_rate, _ = _selection_outcomes(
        validation,
        validation_predictions,
        training_cv_threshold,
    )
    selected_threshold, selected_validation = _best_threshold(
        validation,
        validation_predictions,
    )
    validation_oracle = np.asarray(
        [
            (
                float(validation.target_ious[start:end].max())
                if start < end
                else float(validation.current_ious[index])
            )
            for index, (start, end) in enumerate(
                zip(validation.offsets[:-1], validation.offsets[1:], strict=True)
            )
        ],
        dtype=np.float64,
    )
    validation_summary = {
        "current": _summary(validation.current_ious),
        "raw_candidate_oracle": _summary(validation_oracle),
        "training_cv_threshold": {
            **_summary(cv_threshold_outcomes),
            "replacement_rate": cv_replacement_rate,
        },
        "validation_selected_threshold": selected_validation,
    }
    validation_gain = selected_validation["mean_iou"] - validation_summary["current"]["mean_iou"]
    accepted = (
        validation_gain >= args.minimum_validation_gain
        and selected_validation["iou50_rate"] >= validation_summary["current"]["iou50_rate"]
    )
    artifact = {
        "estimator": estimator,
        "feature_names": training.feature_names,
        "decision_threshold": selected_threshold,
        "selected_model": selected_model,
        "seed": args.seed,
        "accepted_for_heldout_evaluation": accepted,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_output)
    model_hash = hashlib.sha256(args.model_output.read_bytes()).hexdigest()
    report = {
        "seed": args.seed,
        "feature_names": training.feature_names,
        "training_image_count": len(training.image_names),
        "training_candidate_count": int(training.features.shape[0]),
        "validation_image_count": len(validation.image_names),
        "validation_candidate_count": int(validation.features.shape[0]),
        "training": {
            "current": _summary(training.current_ious),
            "cross_validation": cv_results,
        },
        "selected_model": selected_model,
        "training_cv_threshold": training_cv_threshold,
        "decision_threshold": selected_threshold,
        "validation": validation_summary,
        "minimum_validation_gain": args.minimum_validation_gain,
        "accepted_for_heldout_evaluation": accepted,
        "model_artifact": {"path": str(args.model_output.resolve()), "sha256": model_hash},
        "inputs": {
            "training_report": str(args.training_report.resolve()),
            "validation_report": str(args.validation_report.resolve()),
        },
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
