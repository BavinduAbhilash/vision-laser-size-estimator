# Model weights

Model binaries are intentionally excluded from Git. Place a YOLO segmentation checkpoint here
and set `segmentation.model_path` in `configs/default.yaml`. Install the optional backend with:

```powershell
uv sync --extra yolo
```

The application never downloads model weights automatically. Mock mode needs no model file.

For custom training, place a local pretrained **segmentation** checkpoint at
`models/base-seg.pt`, prepare the dataset described in `data/segmentation/README.md`, and run:

```powershell
uv run python scripts/train_segmentation.py --device 0
```

Use `--device cpu` when CUDA is unavailable. The command audits every polygon and paired external
distance before training, then copies the best checkpoint to `models/yolo-seg.pt` and writes
held-out metrics to `models/yolo-seg.metrics.json` when a test split is present.
