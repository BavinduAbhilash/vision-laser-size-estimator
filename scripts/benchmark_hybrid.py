from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from size_estimator.training.benchmark import benchmark_hybrid_main_object_selection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tune a primary-to-fallback mask decision on 100+ labeled web images"
    )
    parser.add_argument("--model", type=Path, default=Path("models/yolo-seg.pt"))
    parser.add_argument("--fallback-model", type=Path, default=Path("models/sam2.1_t.pt"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/openimages-generic"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--trigger-confidences",
        type=float,
        nargs="+",
        default=[0.18, 0.2, 0.25, 0.3, 0.35],
    )
    parser.add_argument(
        "--trigger-qualities",
        type=float,
        nargs="+",
        default=[0.2, 0.25, 0.3],
    )
    parser.add_argument(
        "--fallback-policies",
        choices=["balanced", "salient"],
        nargs="+",
        default=["balanced", "salient"],
    )
    parser.add_argument("--fallback-image-size", type=int, default=1024)
    parser.add_argument("--fallback-confidence", type=float, default=0.8)
    parser.add_argument("--minimum-containments", type=float, nargs="+", default=[0.0])
    parser.add_argument("--minimum-expansion", type=float, default=1.15)
    parser.add_argument("--maximum-expansion", type=float, default=20.0)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/hybrid-seg.benchmark.json"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = benchmark_hybrid_main_object_selection(
        args.model,
        args.fallback_model,
        args.dataset_root,
        split=args.split,
        sample_size=args.sample_size,
        seed=args.seed,
        trigger_confidences=tuple(args.trigger_confidences),
        trigger_qualities=tuple(args.trigger_qualities),
        fallback_policies=tuple(args.fallback_policies),
        minimum_primary_containments=tuple(args.minimum_containments),
        fallback_image_size=args.fallback_image_size,
        fallback_confidence_threshold=args.fallback_confidence,
        minimum_expansion=args.minimum_expansion,
        maximum_expansion=args.maximum_expansion,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    best = report["best"]
    print(f"Random labeled web images evaluated: {report['sample_size']}")
    print(
        "Best hybrid: "
        f"trigger_conf={best['trigger_confidence']} "
        f"trigger_quality={best['trigger_quality']} "
        f"fallback={best['fallback_policy']} mean IoU={best['mean_iou']:.4f} "
        f"containment={best['minimum_primary_containment']} "
        f"IoU50={best['iou50_rate']:.1%} sources={best['source_counts']}"
    )
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
