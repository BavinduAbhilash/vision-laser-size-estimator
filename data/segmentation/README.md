# Segmentation training data

Keep local training data in this directory using the following structure:

```text
data/segmentation/
  images/train/       # camera frames
  images/val/
  images/test/
  labels/train/       # same stem as each image, .txt extension
  labels/val/
  labels/test/
  metadata.csv
```

Each non-empty label line is one YOLO segmentation polygon:

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

Coordinates are normalized to 0..1. Use a genuinely empty `.txt` label for an intentional
background image. Do not use a detection bounding box: physical area accuracy requires a
tight polygon around the visible object boundary.

`metadata.csv` pairs every frame with its synchronized laser reading:

```csv
image,distance_mm,known_width_mm,known_height_mm,capture_group
images/train/object_000001.jpg,400.2,200.0,120.0,session_01
images/val/object_000201.jpg,401.1,200.0,120.0,session_04
```

Only `image` and `distance_mm` are required by the checker. Known dimensions support later
end-to-end accuracy testing. Split whole capture groups, not adjacent frames from the same
video, so validation images are genuinely independent.
