# Vision- and Laser-Based Adaptive Object Size Estimation

A foundational computer-vision and embedded-systems framework for estimating the width,
height, and visible planar area of one segmented object. It combines a calibrated camera,
one laser distance reading, mask-based pinhole projection, and an adaptive rectangular
quadtree visualization.

The segmentation mask is the primary measurement source. The quadtree is a weighted
approximation used to visualize how boundary regions receive finer cells; it does not replace
the pixel-mask calculation.

## Assumptions and limitations

Version 0.1 assumes one approximately flat object, approximately perpendicular to the camera,
with its visible surface close to a single distance. It estimates visible 2D area, not volume.
A single-point laser reading is not a depth map and cannot describe curved surfaces, object
tilt, occlusion, or depth variation. Accuracy depends on real camera calibration, correct laser
alignment, segmentation quality, and a laser spot that lands on the measured object.

The initial pinhole equations are:

```text
width_mm  = pixel_width * distance_mm / fx
height_mm = pixel_height * distance_mm / fy
area_mm2  = mask_pixel_count * distance_mm^2 / (fx * fy)
```

They are applied to the undistorted frame and its segmentation mask.

## Architecture

```mermaid
flowchart LR
    Camera[CameraSource] --> Sync[MeasurementSynchronizer]
    Laser[DistanceSensor] --> Sync
    SimWorld[Deterministic simulation world] -.-> SimCamera[Simulated camera]
    SimWorld -.-> SimLaser[TCP laser simulator]
    SimCamera -. CameraSource .-> Camera
    SimLaser -. socket serial protocol .-> Laser
    Sync --> Undistort[Calibration and undistortion]
    Undistort --> Segmenter[ObjectSegmenter]
    Segmenter --> Mask[Cleaned primary mask]
    Mask --> Projection[Mask-based projection]
    Laser --> Projection
    Calibration[Camera intrinsics] --> Projection
    Mask --> Quadtree[Adaptive quadtree]
    Laser --> Quadtree
    Calibration --> Quadtree
    Projection --> Result[MeasurementResult]
    Quadtree --> Result
    Result --> Overlay[Annotated frame and JSON]
```

The hardware-facing `CameraSource`, `DistanceSensor`, and `ObjectSegmenter` protocols are
dependency-injected into the pipeline. OpenCV, serial, YOLO, and mock implementations can be
replaced independently. Projection code is isolated so a homography, calibrated plane,
depth camera, or multi-point ranging backend can be introduced without rewriting acquisition.

## Installation

Install `uv`, then create a managed Python 3.12 environment and install the locked core and
development dependencies:

```powershell
py -m pip install --user uv
py -m uv python install 3.12
py -m uv sync
```

The generated `.venv` stays inside the project. The committed `uv.lock` pins the complete
dependency graph.

YOLO and its larger ML dependencies are optional so the mock demo remains lightweight:

```powershell
py -m uv sync --extra yolo
```

## Mock demo

No camera, laser sensor, model weights, or network download is required:

```powershell
py -m uv run python scripts/run_demo.py
```

The demo creates a deterministic irregular green object, uses the example intrinsics and a
600 mm mock distance, runs the complete pipeline, prints the dimensions and areas, and writes
an annotated PNG plus JSON to `data/outputs/`. Curved boundaries produce smaller quadtree cells
than homogeneous interior regions.

To display the result as well as save it:

```powershell
py -m uv run python scripts/run_demo.py --display
```

## Hardware simulation

The hardware simulator exercises the production-facing interfaces without physical equipment.
A shared monotonic world controls both object scale in a calibrated synthetic camera and the
laser's true distance. The laser simulator exposes a TCP byte stream consumed by PySerial's
`socket://` transport, so serial framing, malformed-line rejection, range checks, timeouts,
stale detection, and median filtering use the same implementation as a COM device.

Run the synchronized nominal scenario:

```powershell
py -m uv run python scripts/run_hardware_simulation.py --config configs/hardware-simulation.yaml
```

Run the deterministic fault scenario:

```powershell
py -m uv run python scripts/run_hardware_simulation.py --config configs/hardware-simulation-faults.yaml
```

The fault profile combines a moving distance, camera noise and dropped frames, laser bias,
Gaussian noise, malformed messages, dropped samples, and outliers. Every run is reproducible
from `simulation.seed`. The session continues through scheduled camera faults and records:

- expected and measured distance for every frame;
- measurement validity, dimensions, area, warnings, and transport errors;
- client connections, generated/valid/malformed/dropped/outlier samples, forced disconnects,
  and bytes sent;
- selected annotated frames and a timestamped JSON session report.

Each scenario also has machine-readable acceptance gates for minimum valid-frame fraction,
maximum mean absolute distance error, and maximum mean dimension error. The runner exits with
status `2` when those criteria fail, making the simulation suitable for automated regression
checks. Fault scenarios can intentionally use wider limits than nominal calibration checks.

Key controls live under `simulation.distance`, `simulation.camera`, and `simulation.laser`.
Set any `*_every_n_*` value to zero to disable that fault. Set the laser port to `0` in tests
or programmatic runs to request an available operating-system port. A nonzero
`disconnect_after_samples` forces repeatable transport disconnects; the session runner records
the failed frame and reconnects the real serial adapter for subsequent frames.

For two-process protocol testing, start only the virtual laser in one terminal:

```powershell
py -m uv run python scripts/simulate_distance_sensor.py --config configs/hardware-simulation.yaml
```

Then connect the regular application from another terminal:

```powershell
py -m uv run size-estimator --config configs/hardware-simulation.yaml --mode simulation
```

Use the synchronized runner for dynamic-distance accuracy tests because it shares one clock
between camera and laser. The standalone server is useful for firmware-host protocol testing,
serial diagnostics, and static-distance scenarios. It can stop automatically with
`--duration-seconds 30`.

## Camera test

Set `runtime.mode: hardware` and the camera index or source path in the YAML file, then run:

```powershell
py -m uv run python scripts/test_camera.py --config configs/default.yaml
```

Use `--save data/samples/camera-test.png` on a headless machine. A still-image path uses the
image adapter; a video path uses OpenCV's recorded-source adapter.

## Checkerboard calibration

Capture checkerboard views interactively with Space, then calibrate and save YAML:

```powershell
py -m uv run python scripts/calibrate_camera.py --columns 9 --rows 6 --square-size-mm 25 --output configs/calibration.yaml
```

Or calibrate from an existing directory:

```powershell
py -m uv run python scripts/calibrate_camera.py --images-dir data/calibration --columns 9 --rows 6 --square-size-mm 25 --output configs/calibration.yaml
```

The output contains image dimensions, `fx`, `fy`, `cx`, `cy`, distortion coefficients,
reprojection RMS error, checkerboard metadata, and an optional laser-distance offset. Hardware
measurement refuses to start if the configured calibration file is missing or invalid.

## Distance sensor

The serial adapter expects one ASCII reading per line:

```text
DIST_MM:523.4
```

Configure `serial.port`, baud rate, timeout, valid distance limits, median window, and stale
threshold in `configs/default.yaml`; no serial port is embedded in code. Malformed and
out-of-range lines are discarded. Valid readings pass through a rolling median filter. If no
fresh line arrives, the adapter marks an expired cached reading stale and the pipeline rejects
the measurement.

Test the configured source with:

```powershell
py -m uv run python scripts/test_distance_sensor.py --mode hardware --samples 10
```

## YOLO segmentation

Install the optional backend, place a local Ultralytics segmentation checkpoint under
`models/`, and update the configuration:

```yaml
segmentation:
  backend: yolo
  model_path: models/yolo-seg.pt
  confidence_threshold: 0.5
  device: cpu
```

The adapter selects the detected mask with the largest pixel area. Set `device: cuda:0` only
after installing a CUDA-compatible PyTorch stack. The application does not download weights
automatically and reports a direct error when the configured file or optional package is
missing.

## Hardware mode

Create a hardware-specific YAML file with a real calibration path, camera source, serial port,
and segmentation backend. Then run:

```powershell
py -m uv run size-estimator --config configs/hardware.yaml --mode hardware --display
```

The first hardware integration should verify camera resolution and calibration, confirm laser
spot alignment on a known flat target, and measure a traceable reference rectangle at several
distances before evaluating model segmentation. Simulation validates software behavior and
fault recovery, but it does not model electrical timing, lens manufacturing variation, laser
beam divergence, rolling shutter, USB driver behavior, or MCU scheduling jitter.

## Quality checks

```powershell
py -m uv run pytest
py -m uv run ruff format --check .
py -m uv run ruff check .
py -m uv run mypy src scripts tests
```

Ruff can apply formatting with `py -m uv run ruff format .`.

## Project layout

```text
configs/                    Typed runtime and calibration YAML
data/                       Calibration captures, samples, and generated outputs
models/                     Local model weights (ignored by Git)
scripts/                    Demo, camera, sensor, and calibration entry points
src/size_estimator/
  acquisition/              Camera and serial/mock distance adapters
  calibration/              Calibration loading and checkerboard calibration
  domain/                   Protocols and typed result models
  geometry/                 Pinhole projection, mask measurement, quadtree
  pipeline/                 Ordered end-to-end measurement flow
  simulation/               Shared world, camera, TCP laser, telemetry, session runner
  vision/                   Mock/YOLO segmenters and mask cleanup
  visualization/            Segmentation, cells, and measurement overlay
tests/                      Deterministic unit, mock, serial, and simulation tests
```

## Future depth support

A depth camera can supply a per-pixel depth plane through a new range interface and projection
strategy. A multi-laser setup can provide sampled plane fitting before projection. In both
cases, retain the mask as the visible-object support, replace the scalar-distance projection,
and extend `MeasurementResult` with uncertainty and depth-quality metadata.
