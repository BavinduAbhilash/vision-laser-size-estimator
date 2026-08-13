# Model weights

> [!IMPORTANT]
> The repository's MIT License applies to original project source code, not to these model
> checkpoints. `yolo-seg.pt`, `yoloe-26s-seg-pf.pt`, and `yolo26m-seg.pt` are distributed under
> Ultralytics' AGPL-3.0 licensing terms. `sam2.1_t.pt` retains the Apache-2.0 terms of Meta's
> Segment Anything 2 project. See [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

The repository includes four runtime checkpoints with distinct roles:

- `yolo-seg.pt` is this project's custom one-class model trained on 10,000 Open Images photos.
- `yoloe-26s-seg-pf.pt` is the upstream Ultralytics prompt-free YOLOE-26s checkpoint. It competes
  with the custom proposal on every image. A frozen validation-derived gate accepts either a
  compatible expansion of a weak primary mask or a YOLOE candidate with at least +0.50 confidence,
  no more than 0.10 lower geometry quality, and at most 3x the primary area. It is not trained by
  this project.
- `yolo26m-seg.pt` is the upstream COCO-pretrained YOLO26m segmentation checkpoint used as a
  complementary everyday-object proposal. `everyday-object-selector.json` is this project's
  portable 132-feature linear gate. It accepts the proposal only when it predicts a positive mask
  IoU gain and agrees with the existing proposal by at least 55%. The checkpoint itself was not
  trained by this project.
- `sam2.1_t.pt` is the upstream SAM2.1 tiny checkpoint used to sharpen an accepted automatic
  proposal from its bounding box and for user-guided click correction. Automatic refinement is
  accepted only at 50% or greater mask agreement and a 0.85x to 1.20x area ratio. It is not a
  model trained by this project.

Set `segmentation.model_path`, `segmentation.refinement_model_path`,
`segmentation.everyday_model_path`, `segmentation.everyday_selector_path`, and
`segmentation.fallback_model_path` in the configuration. Install the optional backend with:

```powershell
uv sync --extra yolo
```

The application never downloads model weights automatically. Mock mode needs no model file. The
benchmark JSON files record reproducible main-object policy evaluations; they are not model
weights and do not claim universal accuracy.
`everyday-object-selector.benchmark.json` records the frozen selector, disjoint holdout, and exact
production-runtime parity checks for the accepted everyday-object path.
`main-object-candidate-research.json` summarizes the accepted and rejected candidate-ranking
experiments and the large gap between raw-candidate recall and automatic selection. The full per-image research
reports stay under ignored `data/outputs/` because they contain dataset filenames and can exceed
60 MB.

The prompt-free checkpoint came from the official
[Ultralytics v8.4.0 asset release](https://github.com/ultralytics/assets/releases/tag/v8.4.0).
Its SHA-256 is
`9F0CEFEA64C48103A917DBC8EA4BAF581AAF6FFA286675861DAFD6FD04826F50`.
The YOLO26m checkpoint came from the same official release. Its SHA-256 is
`16B636F04E8FB6A325B3370F22DC5E5535FF473E384F4D041FD28D788F6EE9F5`; the portable selector's
SHA-256 is `B889897A4946E7B53948178E9B81CE0E13C400A9D8455576559B703786C03710`.

For custom training, place a local pretrained **segmentation** checkpoint at
`models/base-seg.pt`, prepare the dataset described in `data/segmentation/README.md`, and run:

```powershell
uv run python scripts/train_segmentation.py --device 0
```

Use `--device cpu` when CUDA is unavailable. The command audits every polygon and paired external
distance before training, then copies the best checkpoint to `models/yolo-seg.pt` and writes
held-out metrics to `models/yolo-seg.metrics.json` when a test split is present.
