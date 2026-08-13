# Third-party notices

The MIT License in this repository covers original project source code unless a file says
otherwise. It does not replace the licenses attached to third-party software, datasets, or model
artifacts.

## Ultralytics YOLO

The following checkpoints are distributed under the licensing terms published by Ultralytics:

- `models/yolo-seg.pt` — custom checkpoint trained using Ultralytics software and a pretrained
  Ultralytics model.
- `models/yoloe-26s-seg-pf.pt` — upstream prompt-free YOLOE-26s checkpoint.
- `models/yolo26m-seg.pt` — upstream COCO-pretrained YOLO26m segmentation checkpoint.

Ultralytics publishes its open-source software and models under the
[GNU Affero General Public License v3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
and offers a separate enterprise license for uses that do not follow the AGPL-3.0 requirements.
The upstream project and licensing information are available at
[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) and
[Ultralytics Licensing](https://www.ultralytics.com/license).

## Segment Anything 2

`models/sam2.1_t.pt` is the SAM2.1 tiny checkpoint from Meta's Segment Anything 2 project. The
upstream project is distributed under the
[Apache License 2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE).

## Datasets

The repository does not redistribute the Open Images or COCO datasets. Anyone reproducing training
or evaluation must obtain the datasets from their original publishers and comply with the license
attached to each image and annotation source.

The model checksums and download provenance recorded by this project are documented in
[`models/README.md`](models/README.md).
