from __future__ import annotations

import argparse
import json
import logging
import threading
from pathlib import Path

from size_estimator.config import load_config
from size_estimator.simulation.laser_server import LaserSerialSimulator
from size_estimator.simulation.world import SimulationWorld


def main() -> int:
    parser = argparse.ArgumentParser(description="Expose a simulated laser over TCP serial")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/hardware-simulation.yaml"),
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=0.0,
        help="Stop automatically; zero runs until Ctrl+C",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    world = SimulationWorld(config.simulation.distance)
    server = LaserSerialSimulator(world, config.simulation.laser, config.simulation.seed)
    server.start()
    print(f"Serial URL: {server.serial_url}")
    print("Protocol: DIST_MM:<millimetres>")
    stop_event = threading.Event()
    try:
        if args.duration_seconds > 0.0:
            stop_event.wait(args.duration_seconds)
        else:
            while not stop_event.wait(0.5):
                pass
    except KeyboardInterrupt:
        print("Stopping laser simulator")
    finally:
        server.stop()
    print(json.dumps(server.stats().to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
