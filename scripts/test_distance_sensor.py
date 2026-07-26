from __future__ import annotations

import argparse
from pathlib import Path

from size_estimator.config import load_config
from size_estimator.main import create_distance_sensor


def main() -> int:
    parser = argparse.ArgumentParser(description="Read the configured distance sensor")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--mode", choices=("mock", "simulation", "hardware"))
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.mode is not None:
        config = config.model_copy(
            update={"runtime": config.runtime.model_copy(update={"mode": args.mode})}
        )
    sensor = create_distance_sensor(config)
    sensor.open()
    try:
        for _ in range(args.samples):
            reading = sensor.read_distance_mm()
            print(
                f"{reading.timestamp.isoformat()} distance={reading.distance_mm:.2f} mm "
                f"valid={reading.is_valid} stale={reading.is_stale}"
            )
    finally:
        sensor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
