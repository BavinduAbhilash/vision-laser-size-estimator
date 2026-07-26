from __future__ import annotations

import argparse
import logging
from pathlib import Path

from size_estimator.config import load_config
from size_estimator.simulation.runner import run_hardware_simulation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the calibrated camera and serial laser hardware simulator"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/hardware-simulation.yaml"),
    )
    parser.add_argument("--frames", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    runtime_updates: dict[str, object] = {"mode": "simulation"}
    if args.no_save:
        runtime_updates["save_annotated_frame"] = False
        runtime_updates["save_json"] = False
    simulation_updates: dict[str, object] = {}
    if args.frames is not None:
        simulation_updates["frame_count"] = args.frames
    if args.seed is not None:
        simulation_updates["seed"] = args.seed
    config = config.model_copy(
        update={
            "runtime": config.runtime.model_copy(update=runtime_updates),
            "simulation": config.simulation.model_copy(update=simulation_updates),
        }
    )

    report, report_path = run_hardware_simulation(config)
    print(f"Requested frames: {report.requested_frames}")
    print(f"Completed frames: {report.completed_frames}")
    print(f"Valid measurements: {report.valid_measurements}")
    print(f"Valid fraction: {report.valid_fraction:.1%}")
    print(f"Mean absolute distance error: {report.mean_absolute_distance_error_mm:.2f} mm")
    print(f"Mean dimension relative error: {report.mean_dimension_relative_error:.2%}")
    print(f"Injected/transport failures: {report.camera_or_transport_failures}")
    print(f"Laser samples: {report.laser_stats.generated_samples}")
    print(f"Malformed laser samples: {report.laser_stats.malformed_samples}")
    print(f"Dropped laser samples: {report.laser_stats.dropped_samples}")
    print(f"Laser outliers: {report.laser_stats.outlier_samples}")
    if report_path is not None:
        print(f"Simulation report: {report_path}")
    print(f"Acceptance passed: {report.acceptance_passed}")
    return 0 if report.acceptance_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
