from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2

from size_estimator.calibration.camera_calibrator import (
    calibrate_from_images,
    save_calibration,
)


def capture_images(camera_index: int, output_directory: Path, capture_count: int) -> list[Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Unable to open camera index {camera_index}")

    paths: list[Path] = []
    print("Press SPACE to capture a checkerboard view, or Q to finish.")
    try:
        while len(paths) < capture_count:
            success, frame = camera.read()
            if not success or frame is None:
                raise RuntimeError("Camera did not return a frame")
            preview = frame.copy()
            cv2.putText(
                preview,
                f"Captured {len(paths)}/{capture_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (40, 220, 110),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Checkerboard capture", preview)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                path = output_directory / f"checkerboard_{len(paths):03d}.png"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"Unable to save calibration image: {path}")
                paths.append(path)
                print(f"Captured {path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate a camera with checkerboard images")
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--capture-dir", type=Path, default=Path("data/calibration"))
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--capture-count", type=int, default=15)
    parser.add_argument("--columns", type=int, default=9, help="Inner corner columns")
    parser.add_argument("--rows", type=int, default=6, help="Inner corner rows")
    parser.add_argument("--square-size-mm", type=float, default=25.0)
    parser.add_argument("--laser-distance-offset-mm", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("configs/calibration.yaml"))
    args = parser.parse_args()

    if args.images_dir is None:
        image_paths = capture_images(args.camera_index, args.capture_dir, args.capture_count)
    else:
        image_paths = sorted(
            path
            for path in args.images_dir.iterdir()
            if path.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
        )

    intrinsics = calibrate_from_images(
        image_paths,
        checkerboard_columns=args.columns,
        checkerboard_rows=args.rows,
        square_size_mm=args.square_size_mm,
    )
    intrinsics = replace(
        intrinsics,
        laser_distance_offset_mm=args.laser_distance_offset_mm,
    )
    save_calibration(intrinsics, args.output)
    print(f"Calibration saved to {args.output}")
    print(f"Reprojection RMS error: {intrinsics.reprojection_error:.6f} pixels")
    print(f"fx={intrinsics.fx:.3f}, fy={intrinsics.fy:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
