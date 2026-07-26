# Model weights

Model binaries are intentionally excluded from Git. Place a YOLO segmentation checkpoint here
and set `segmentation.model_path` in `configs/default.yaml`. Install the optional backend with:

```powershell
uv sync --extra yolo
```

The application never downloads model weights automatically. Mock mode needs no model file.
