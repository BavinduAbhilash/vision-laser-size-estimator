from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a fresh held-out prediction whenever the best checkpoint changes"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--distance-m", type=float, default=0.75)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--interval-seconds", type=float, default=20.0)
    return parser


def image_paths(directory: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    )


def stable_checkpoint_signature(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    first = path.stat()
    time.sleep(1.0)
    if not path.is_file():
        return None
    second = path.stat()
    signature = (second.st_mtime_ns, second.st_size)
    return signature if signature == (first.st_mtime_ns, first.st_size) else None


def render_prediction(
    checkpoint: Path,
    image: Path,
    output_directory: Path,
    distance_m: float,
    device: str,
) -> int:
    script = Path(__file__).with_name("measure_image.py")
    command = [
        sys.executable,
        str(script),
        str(image),
        "--distance-m",
        str(distance_m),
        "--model",
        str(checkpoint),
        "--device",
        device,
        "--output-directory",
        str(output_directory),
    ]
    result = subprocess.run(command, text=True, timeout=180, check=False)
    return result.returncode


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.distance_m <= 0.0:
        raise SystemExit("--distance-m must be positive")
    if args.interval_seconds < 5.0:
        raise SystemExit("--interval-seconds must be at least 5")
    images = image_paths(args.images_directory)
    if not images:
        raise SystemExit(f"No images found under {args.images_directory}")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    processed_signature: tuple[int, int] | None = None
    image_index = 0
    print(f"Watching best checkpoint: {args.checkpoint.resolve()}", flush=True)
    try:
        while True:
            signature = stable_checkpoint_signature(args.checkpoint)
            if signature is not None and signature != processed_signature:
                image = images[image_index % len(images)]
                print(f"Rendering OUR MODEL prediction for {image.name}", flush=True)
                return_code = render_prediction(
                    args.checkpoint,
                    image,
                    args.output_directory,
                    args.distance_m,
                    args.device,
                )
                image_index += 97
                if return_code == 0:
                    processed_signature = signature
            time.sleep(args.interval_seconds)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
