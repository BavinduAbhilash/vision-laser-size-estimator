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

### Train a distance-balanced object mask

Train the model to segment the object boundary, not to predict the measurement squares. An
externally supplied distance (which a separate laser component can provide later) and calibrated
focal lengths generate those cells deterministically after segmentation:

```text
cell_width_px  = target_cell_size_mm * fx / distance_mm
cell_height_px = target_cell_size_mm * fy / distance_mm
```

Consequently, a farther object receives smaller cells in image pixels while every cell still
represents approximately the configured physical size. Width, height, and area continue to
come from the full-resolution mask; the cells are an auditable adaptive overlay.

Create polygon masks using the layout in `data/segmentation/README.md`. Capture the real camera,
lens, lighting, backgrounds, object poses, and the complete operating distance range. Use at
least five distance bands, with more bands where the object's projected boundary becomes only
a few pixels wide. Keep whole recording sessions in one split so adjacent frames cannot leak
from training into validation or test data.

Record the synchronized laser reading for every image in `metadata.csv`. A useful dataset also
includes empty background frames and hard distractors, using an empty label file for a true
negative. Polygon edges must follow the visible boundary closely because a one-pixel mask error
becomes a larger physical error as distance increases.

Install the optional backend, place a local pretrained segmentation checkpoint at
`models/base-seg.pt`, and train:

```powershell
py -m uv sync --extra yolo
py -m uv run python scripts/train_segmentation.py --device 0
```

The script validates label geometry and paired distance records, reports each split's distance
range, trains at 960 pixels by default,
and copies the best checkpoint to `models/yolo-seg.pt`. For CPU-only training, use
`--device cpu`; use `--help` to change epochs, batch size, image size, and output paths. After
training, set `segmentation.backend: yolo` and test a known flat reference object at held-out
near, middle, and far distances. Segmentation metrics alone are insufficient: accept the model
only when end-to-end width, height, and area errors meet the application's requirements.

#### Public generic-object bootstrap dataset

The project can build a reproducible, scale-balanced dataset from the official Open Images V7
validation masks. The converter merges the source categories into one `object` class, preserves
polygon boundaries, uses deterministic train/validation/test splits, and records its source
metadata. The downloaded images and generated labels stay ignored by Git.

```powershell
py -m uv run python scripts/prepare_openimages_dataset.py --max-images 10000 --workers 12
```

Open Images is useful for generic-object segmentation, but it has no laser distance paired with
each photograph. Use it to bootstrap the mask model, then fine-tune and measure final accuracy on
images captured with the real camera and synchronized distance readings. Review the individual
image licenses before redistributing a dataset; see the official
[Open Images V7 download page](https://storage.googleapis.com/openimages/web/download_v7.html).

On Windows, the lock file selects CUDA 13.2 PyTorch wheels for the optional YOLO dependencies.
Verify the environment before starting a long run:

```powershell
py -m uv sync --extra yolo
py -m uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Train the public bootstrap set on the first GPU. `--workers 0` avoids Windows multiprocessing
loader stalls, while batch 24 fits a 6 GB RTX 4050 at 640 pixels in the tested environment:

```powershell
py -m uv run python scripts/train_segmentation.py --data data/openimages-generic/dataset.yaml --base-model models/base-seg.pt --output models/yolo-seg.pt --epochs 30 --image-size 640 --batch 24 --device 0 --workers 0 --patience 8 --project runs/segment --name openimages-generic-v1 --skip-distance-audit
```

Resume an interrupted run with its full optimizer, scheduler, scaler, and EMA state:

```powershell
py -m uv run python scripts/train_segmentation.py --data data/openimages-generic/dataset.yaml --resume runs/segment/openimages-generic-v1/weights/last.pt --output models/yolo-seg.pt --epochs 30 --image-size 640 --batch 24 --device 0 --workers 0 --patience 8 --project runs/segment --name openimages-generic-v1 --skip-distance-audit
```

Watch a run in the local live dashboard:

```powershell
py -m uv run python scripts/training_dashboard.py --run-directory runs/segment/openimages-generic-v1 --epochs 30
```

Open <http://127.0.0.1:8765>. It refreshes every five seconds and displays validation mask
metrics, the best epoch, training ETA, and NVIDIA utilization, VRAM, and temperature. It also
shows rotating annotated training images, trainer diagnostics, a clearly labeled real-model
prediction, and an interactive scientific projection graph.
The external-distance control spans 0.01–10.00 m. Change it, the focal length, and physical cell
side to inspect the inverse
`cell_px = focal_px * cell_mm / distance_mm` relationship and the renderer's 3–96 pixel clamps.

The reference 30-epoch RTX 4050 run used 8,006 training, 1,026 validation, and 968 held-out test
images. Its official best checkpoint was epoch 29. Validation mask precision/recall were
57.46%/43.73%, mask mAP50 was 46.98%, and mask mAP50–95 was 34.25%. On the untouched test split,
the same checkpoint achieved 55.44%/41.82% precision/recall, 43.85% mask mAP50, and 30.32% mask
mAP50–95. Exact held-out metrics are written to `models/yolo-seg.metrics.json`.

#### Measure one image with an injected distance

Until the physical laser is connected, inject its reading explicitly. The segmenter selects the
largest detected mask as the main object, and the projection layer covers that mask with a regular
physical grid whose pixel cells become smaller as distance increases:

```powershell
py -m uv run python scripts/measure_image.py path/to/photo.jpg --distance-m 0.75 --model models/yolo-seg.pt --device 0
```

The command writes both an annotated image and measurement JSON under `data/outputs/images`.
Physical dimensions are trustworthy only when the picture was captured by the camera described by
the selected calibration file at the calibrated resolution/aspect ratio.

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
