from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from size_estimator.training.benchmark import benchmark_main_object_selection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark main-object selection on at least 100 labeled web images"
    )
    parser.add_argument("--model", type=Path, default=Path("models/yolo-seg.pt"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/openimages-generic"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-sizes", type=int, nargs="+", default=[640, 960])
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.025, 0.05, 0.1, 0.15, 0.2, 0.25],
    )
    parser.add_argument(
        "--selection-policies",
        choices=["largest", "confidence", "balanced", "salient"],
        nargs="+",
        default=["largest", "confidence", "balanced", "salient"],
    )
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/yolo-seg.benchmark.json"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = benchmark_main_object_selection(
        args.model,
        args.dataset_root,
        split=args.split,
        sample_size=args.sample_size,
        seed=args.seed,
        image_sizes=tuple(args.image_sizes),
        confidence_thresholds=tuple(args.thresholds),
        selection_policies=tuple(args.selection_policies),
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    best = report["best"]
    print(f"Random labeled web images evaluated: {report['sample_size']}")
    print(
        "Best: "
        f"imgsz={best['image_size']} conf={best['confidence_threshold']} "
        f"selection={best['selection_policy']} mean IoU={best['mean_iou']:.4f} "
        f"IoU50={best['iou50_rate']:.1%} detection={best['detection_rate']:.1%}"
    )
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
