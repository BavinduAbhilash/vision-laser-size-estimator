from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from size_estimator.config import load_config
from size_estimator.main import create_camera


def main() -> int:
    parser = argparse.ArgumentParser(description="Open the configured camera or image source")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    camera = create_camera(config)
    camera.open()
    try:
        frame = camera.read_frame()
    finally:
        camera.close()

    print(f"Captured frame: {frame.shape[1]} x {frame.shape[0]}")
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.save), frame):
            raise OSError(f"Unable to save frame: {args.save}")
        print(f"Saved frame: {args.save}")
    else:
        cv2.imshow("Camera test", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
