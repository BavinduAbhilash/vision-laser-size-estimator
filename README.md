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
    Undistort --> Trained[Trained YOLO]
    Undistort --> YOLOE[Prompt-free YOLOE]
    Undistort --> Everyday[COCO YOLO26m everyday-object model]
    Trained --> CandidateGate{Frozen YOLO/YOLOE gate}
    YOLOE --> CandidateGate
    CandidateGate --> Proposal[Current object proposal]
    Proposal --> EverydayGate{Frozen conservative selector}
    Everyday --> EverydayGate
    EverydayGate --> SAMBox[SAM2 box refinement]
    SAMBox --> Agreement{Agreement and area gate}
    Agreement --> Segmenter[Selected object mask]
    UserClick[Optional user click] --> SAMPoint[SAM2 point correction]
    SAMPoint --> Segmenter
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

If an editor reports `.venv\Scripts\python.exe: No module named pip`, restore pip inside that
environment and synchronize it again:

```powershell
.\.venv\Scripts\python.exe -m ensurepip --upgrade
py -m uv sync --extra yolo
```

The project uses `uv` for normal package management; the `pip` package is included in the locked
development environment so VS Code's package discovery also succeeds.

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

## Hybrid object segmentation

Install the optional backend, place a local Ultralytics segmentation checkpoint under
`models/`, and update the configuration:

```yaml
segmentation:
  backend: hybrid
  model_path: models/yolo-seg.pt
  confidence_threshold: 0.15
  refinement_model_path: models/yoloe-26s-seg-pf.pt
  refinement_confidence_threshold: 0.05
  refinement_image_size: 640
  everyday_candidate_enabled: true
  everyday_model_path: models/yolo26m-seg.pt
  everyday_selector_path: models/everyday-object-selector.json
  everyday_confidence_threshold: 0.025
  everyday_image_size: 640
  minimum_primary_containment: 0.8
  minimum_fallback_expansion: 1.15
  maximum_fallback_expansion: 20.0
  always_compare_fallback: true
  minimum_competing_confidence_advantage: 0.5
  maximum_competing_quality_deficit: 0.1
  maximum_competing_area_ratio: 3.0
  fallback_model_path: models/sam2.1_t.pt
  fallback_confidence_threshold: 0.8
  box_refinement_enabled: true
  minimum_box_refinement_agreement: 0.5
  minimum_box_refinement_area_ratio: 0.85
  maximum_box_refinement_area_ratio: 1.2
  device: "0"
```

The trained YOLO, prompt-free YOLOE, and COCO-pretrained YOLO26m models run for every image. YOLO
uses the benchmark-selected largest-mask policy; YOLOE uses a saliency score that penalizes tiny fragments
and full-frame wall/floor masks. A frozen selection gate keeps the original containment rule for a
weak primary mask and can also accept a competing YOLOE mask when its confidence advantage is at
least 0.50, its geometry quality is no more than 0.10 lower, and its area is at most 3x the custom
proposal. A portable validation-trained selector then considers the YOLO26m everyday-object mask.
It can replace the current proposal only when it predicts a positive IoU gain and the masks agree
by at least 55%. This final rule passed validation, two development seeds, and a separate 100-image
holdout that excluded every previously evaluated test image. SAM2 then receives the selected
proposal's bounding box and
sharpens its boundary. That result is accepted only when mask agreement is at least 50% and its
area is 0.85x to 1.20x the proposal. SAM2 also provides the user-guided
**Correct mask** click. A tentative low-quality outline remains visible in both upload and camera
workflows, but physical size is withheld below `mask.minimum_measurement_quality`. Model provenance
is shown in the UI, so upstream refinement is never
presented as output from the custom-trained model. Set `everyday_candidate_enabled: false` to
disable the third proposal, use `backend: yolo` to disable all refinement, or
`box_refinement_enabled: false` to skip automatic SAM2 sharpening. The application does not
download weights automatically and reports a direct error when a configured file or optional
package is missing.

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

Resume an interrupted run that still has its full optimizer, scheduler, scaler, and EMA state:

```powershell
py -m uv run python scripts/train_segmentation.py --data data/openimages-generic/dataset.yaml --resume runs/segment/openimages-generic-v1/weights/last.pt --output models/yolo-seg.pt --epochs 30 --image-size 640 --batch 24 --device 0 --workers 0 --patience 8 --project runs/segment --name openimages-generic-v1 --skip-distance-audit
```

Ultralytics strips optimizer state when a run finishes. Do not pass a completed stripped checkpoint
to `--resume`; start an explicit low-rate fine-tune from its exported weights instead:

```powershell
py -m uv run python scripts/train_segmentation.py --data data/openimages-generic/dataset.yaml --base-model models/yolo-seg.pt --output models/yolo-seg-finetuned.pt --epochs 6 --image-size 640 --batch 24 --device 0 --workers 0 --patience 4 --optimizer MuSGD --learning-rate 0.0001 --final-learning-rate-factor 0.5 --warmup-epochs 0 --close-mosaic 6 --project runs/segment --name openimages-generic-finetune --skip-distance-audit
```

#### Start the localhost demonstration

On Windows, double-click `start-demo.cmd` or run this one command from the repository root:

```powershell
.\start-demo.cmd
```

The launcher installs the locked YOLO/CUDA dependencies, starts the UI at
<http://127.0.0.1:8765>, and opens it in the default browser. The equivalent manual commands are:

```powershell
py -m uv sync --extra yolo
py -m uv run python scripts/training_dashboard.py --open-browser
```

Use `--device cpu` on a computer without a compatible NVIDIA GPU. The dashboard defaults to
`models/yolo-seg.pt`, `configs/calibration.example.yaml`, the completed 30-epoch run directory,
and port 8765; every setting can be overridden with `--help`.

At the top of the UI, drop or select any decodable JPEG, PNG, or WebP image, including an image
exported by WhatsApp. The custom model, YOLOE, and validated everyday-object model provide
competing main-object proposals. Frozen conservative gates choose between them, and SAM2 sharpens
the accepted proposal from
its bounding box when the two masks agree. If the intended object is ambiguous,
choose **Correct mask** and click inside it; the click selects the strongest complete SAM2
candidate containing that point. Enter or slide the separate external distance from 0.01 to 10.00
m and change the physical square side if needed. The annotated image, model source,
confidence, geometry quality, width, height, visible area, projected square dimensions, and cell
count update in the browser. Changing only distance reuses the detected mask instead of running
inference again.

After checking the outline, choose **Training**, **Validation**, or **Final test** and click
**Approve mask for learning**. Approval is explicit: uploads are never saved automatically. The UI
writes a lossless image, mask PNG, normalized YOLO polygon, and provenance metadata under
`data/feedback`, together with a ready-to-use `dataset.yaml`. Correct the mask with a SAM2 click
before approval when needed. The directory is gitignored because it can contain private camera
images.

Use training examples to adapt the model, validation examples for model and threshold choices, and
final-test examples only for the final acceptance measurement. Once both training and validation
contain representative approved images, a conservative target-domain fine-tune can be started with:

```powershell
py -m uv run python scripts/train_segmentation.py --data data/feedback/dataset.yaml --base-model models/yolo-seg.pt --output models/yolo-seg-target.pt --epochs 30 --image-size 640 --batch 8 --device 0 --workers 0 --patience 8 --optimizer AdamW --learning-rate 0.00005 --final-learning-rate-factor 0.2 --warmup-epochs 0.5 --close-mosaic 10 --project runs/segment --name target-feedback-v1 --skip-distance-audit
```

Do not replace `models/yolo-seg.pt` merely because training loss falls. Benchmark the candidate on
at least 100 untouched, approved final-test images and adopt it only if the defined metric improves:

```powershell
py -m uv run python scripts/benchmark_segmentation.py --model models/yolo-seg-target.pt --dataset-root data/feedback --split test --sample-size 100 --device 0 --output models/yolo-seg-target-test.benchmark.json
```

To watch a different training run in the same UI:

```powershell
py -m uv run python scripts/training_dashboard.py --run-directory runs/segment/my-run --epochs 30 --open-browser
```

The training section refreshes every five seconds and displays validation mask metrics, the best
epoch, training ETA, and NVIDIA utilization, VRAM, and temperature. It also shows rotating
annotated training images, trainer diagnostics, a clearly labeled real-model prediction, and an
interactive scientific projection graph.
The external-distance control spans 0.01–10.00 m. Change it, the focal length, and physical cell
side to inspect the inverse
`cell_px = focal_px * cell_mm / distance_mm` relationship and the renderer's 3–96 pixel clamps.

The reference 30-epoch RTX 4050 run used 8,006 training, 1,026 validation, and 968 held-out test
images. Its official best checkpoint was epoch 29. Validation mask precision/recall were
57.46%/43.73%, mask mAP50 was 46.98%, and mask mAP50–95 was 34.25%. On the untouched test split,
the same checkpoint achieved 55.44%/41.82% precision/recall, 43.85% mask mAP50, and 30.32% mask
mAP50–95. Exact held-out metrics are written to `models/yolo-seg.metrics.json`.

#### Main-object optimization benchmark

The selection policy was optimized on seeded random samples of labeled Open Images V7 web photos,
not on the untouched test split. The custom model evaluated 200 validation images. Its best setting
was 640 px, confidence 0.15, and largest-mask selection: 0.5056 mean IoU, 54.0% of images at
IoU >= 0.50, and a 94.0% detection rate. Automatic SAM2 was separately evaluated on 100 images at
1024 px; its best balanced policy reached 0.2705 mean IoU, 29.0% at IoU >= 0.50, and 100% detection.
On the same seeded 100-image sample, YOLO alone reached 0.5214 mean IoU / 57.0% IoU >= 0.50,
while automatic SAM2 fallback reached 0.4764 / 51.0% and was therefore not adopted as a general
automatic replacement. Prompt-free YOLOE-26s alone reached 0.4344 / 47.0%, but it corrected a
complementary subset of custom-model failures. A validation-only sweep therefore added the frozen
dual-proposal rule described above. Before SAM2, it improved the 100-image validation sample from
0.5303 mean IoU / 58% IoU50 to 0.5574 / 62%. It also improved untouched test seed 2026 from
0.4562 / 50% to 0.4725 / 53%, and independent test seed 2027 from 0.5196 / 58% to 0.5418 / 60%.

The unchanged deployed SAM2 gate requires at least 50% proposal agreement and a 0.85x–1.20x area
ratio. The complete pipeline reaches 0.5662 mean IoU / 62% IoU50 on validation, 0.4901 / 52% on
untouched test seed 2026, and 0.5638 / 62% on untouched test seed 2027. Each report records the
deployed gate separately from its diagnostic per-dataset best sweep, plus the source-selection
oracle, so measured behavior cannot be confused with an unattainable ground-truth choice.
The complete reproducible reports, including seed and sampled image IDs, are stored in
`models/yolo-seg.benchmark.json`, `models/yolo-seg.benchmark-100.json`,
`models/sam2.1-t.benchmark.json`, `models/hybrid-seg.benchmark.json`,
`models/yolo-yoloe26s-containment.benchmark.json`,
`models/sam2-box-refinement-val100.benchmark.json`, and
`models/sam2-box-refinement-test100.benchmark.json`, and
`models/sam2-box-refinement-test100-seed2027.benchmark.json`.

The accepted everyday-object addition uses the official COCO-pretrained YOLO26m segmentation
checkpoint and a portable 132-feature ridge selector. With the rule frozen at predicted IoU gain
greater than zero and at least 55% agreement, proposal-only mean IoU improved from 0.5555 to 0.5601
on a new 100-image final holdout; IoU50 remained 60% and IoU75 remained 52%. The production classes
matched all 100 offline selector decisions exactly. With the existing SAM2 refinement enabled, mean
IoU changed from 0.5777 to 0.5778 while IoU50 remained 60% and IoU75 remained 56%. The accepted
artifact, hashes, splits, and exact values are recorded in
`models/everyday-object-selector.benchmark.json`.

An additional candidate-recall study evaluated every raw custom-YOLO and YOLOE mask rather than
only each model's default selection. On the seeded 100-image validation sample, at least one raw
candidate reached IoU 0.50 in 95% of images, but the deployed observable selector reached 62%.
This identifies candidate ranking—not candidate generation—as the main remaining bottleneck.
Geometry, CLIP semantics, and BiRefNet foreground agreement were evaluated with image-grouped
cross-validation. Those alternatives failed the frozen validation and held-out acceptance gates,
so none of their rejected rankers or checkpoints was installed. Only the later validated YOLO26m
selector described above was added to the runtime. Aggregate results and exact upstream revisions
are recorded
in `models/main-object-candidate-research.json`.

Microsoft Florence-2 semantic boxes were also tested as candidate guidance. A conservative rule
improved proposal-only validation from 0.5574 / 62% to 0.5628 / 63%, but fell to 0.4374 / 48% on
the first held-out seed versus the unchanged 0.4725 / 53% baseline. It was rejected before runtime
integration or evaluation on another test seed.

A further six-epoch, low-learning-rate continuation trained all 8,006 training images with mosaic
disabled. Its best single-model validation sweep reached 0.5130 mean IoU / 55.5% IoU50, but the
unchanged dual-proposal pipeline fell from 0.5574 / 62% to 0.5360 / 59% at the deployed confidence
and to 0.5491 / 60% at the candidate's preferred confidence. Held-out mask mAP also fell slightly,
so the checkpoint was rejected and is not distributed as the runtime model.

Install the optional reproducibility dependencies and inspect raw candidates with:

```powershell
py -m uv sync --extra yolo --extra research
py -m uv run python scripts/benchmark_box_refinement.py --split val --sample-size 100 --seed 2026 --skip-sam --record-raw-candidates --output data/outputs/raw-candidates-val100.json
```

Run the benchmark on at least 100 labeled images with:

```powershell
py -m uv run python scripts/benchmark_segmentation.py --model models/yolo-seg.pt --sample-size 200 --device 0
py -m uv run python scripts/benchmark_hybrid.py --model models/yolo-seg.pt --fallback-model models/yoloe-26s-seg-pf.pt --sample-size 100 --fallback-image-size 640 --fallback-confidence 0.05 --minimum-containments 0.5 0.7 0.8 0.9 --device 0 --output models/yolo-yoloe26s-containment.benchmark.json
py -m uv run python scripts/benchmark_box_refinement.py --split val --sample-size 100 --device 0 --output models/sam2-box-refinement-val100.benchmark.json
py -m uv run python scripts/benchmark_box_refinement.py --split test --sample-size 100 --device 0 --output models/sam2-box-refinement-test100.benchmark.json
py -m uv run python scripts/benchmark_box_refinement.py --split test --sample-size 100 --seed 2027 --device 0 --output models/sam2-box-refinement-test100-seed2027.benchmark.json
```

These are mask-IoU results, not background-dominated pixel accuracy. They do **not** establish 99%
accuracy on arbitrary pictures. “Main object” can be subjective, and Open Images annotations are
not exhaustive for every visible object. A genuine 99% requirement needs a defined metric and a
representative, fully labeled acceptance set from the target camera/domain. The UI's model score
is also not the same thing as measured accuracy.

#### Measure one image with an injected distance

Until the physical laser is connected, inject its reading explicitly. The hybrid segmenter applies
the same frozen three-source proposal selection as the UI, and the projection layer covers the
mask with a regular physical grid whose pixel cells become smaller as distance increases:

```powershell
py -m uv run python scripts/measure_image.py path/to/photo.jpg --distance-m 0.75 --model models/yolo-seg.pt --device 0
```

The command writes both an annotated image and measurement JSON under `data/outputs/images`.
Low-quality proposals are still outlined for inspection, while their JSON measurement is marked
invalid and reports no dimensions.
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

## Licensing

The original source code in this repository is released under the MIT License. Model checkpoints
and third-party dependencies retain their upstream licenses and are not covered by the repository's
MIT License. In particular, the included Ultralytics checkpoints, including the custom checkpoint
trained with Ultralytics, are distributed under Ultralytics' AGPL-3.0 terms; the SAM2 checkpoint is
distributed under the Apache-2.0 terms used by Meta's Segment Anything 2 project.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [models/README.md](models/README.md) for
artifact provenance, checksums, and license links. Commercial users are responsible for confirming
that their intended deployment complies with the applicable upstream terms.

## Future depth support

A depth camera can supply a per-pixel depth plane through a new range interface and projection
strategy. A multi-laser setup can provide sampled plane fitting before projection. In both
cases, retain the mask as the visible-object support, replace the scalar-distance projection,
and extend `MeasurementResult` with uncertainty and depth-quality metadata.
