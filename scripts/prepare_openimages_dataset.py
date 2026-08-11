from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from size_estimator.training.openimages import HEX_PREFIXES, prepare_openimages_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and convert a balanced Open Images generic-object segmentation set"
    )
    parser.add_argument("--output", type=Path, default=Path("data/openimages-generic"))
    parser.add_argument("--work-directory", type=Path, default=Path("data/downloads/openimages-v7"))
    parser.add_argument("--max-images", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--prefixes",
        default="".join(HEX_PREFIXES),
        help="Mask archive prefixes to use (default: all hexadecimal prefixes)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prefixes = tuple(dict.fromkeys(args.prefixes.lower()))
    summary = prepare_openimages_dataset(
        args.output,
        args.work_directory,
        maximum_images=args.max_images,
        workers=args.workers,
        seed=args.seed,
        prefixes=prefixes,
    )
    print(f"Dataset root: {summary.output_root}")
    print(f"Images: {summary.downloaded_images}/{summary.selected_images}")
    print(f"Instances: {summary.written_instances}")
    print(f"Source categories represented: {summary.source_classes}")
    print(f"Splits: {summary.split_counts}")
    print(f"Object-scale bins: {summary.scale_bin_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
