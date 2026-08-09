# Model weights

The repository includes two runtime checkpoints:

- `yolo-seg.pt` is this project's custom one-class model trained on 10,000 Open Images photos.
- `sam2.1_t.pt` is the upstream SAM2.1 tiny checkpoint used only for weak-mask fallback and
  user-guided correction; it is not a model trained by this project.

Set `segmentation.model_path` and `segmentation.fallback_model_path` in the configuration. Install
the optional backend with:

```powershell
uv sync --extra yolo
```

The application never downloads model weights automatically. Mock mode needs no model file. The
benchmark JSON files record reproducible main-object policy evaluations; they are not model
weights and do not claim universal accuracy.

For custom training, place a local pretrained **segmentation** checkpoint at
`models/base-seg.pt`, prepare the dataset described in `data/segmentation/README.md`, and run:

```powershell
uv run python scripts/train_segmentation.py --device 0
```

Use `--device cpu` when CUDA is unavailable. The command audits every polygon and paired external
distance before training, then copies the best checkpoint to `models/yolo-seg.pt` and writes
held-out metrics to `models/yolo-seg.metrics.json` when a test split is present.
