# YOLOscope

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25767726.svg)](https://doi.org/10.5281/zenodo.25767726)

Take a YOLO detector apart, change it, check every change against Ultralytics, run your trained model on real images and test sets, train on a GPU, and write the report.

YOLOscope runs in your browser. Nothing is uploaded: your images, labels and models stay on your computer. A small Python helper adds live checks in Ultralytics, training and testing on your own GPU machine.

![YOLOscope](docs/yoloscope.png)

## What it does

- **Explore any YOLO model** block by block: shapes, parameters, GFLOPs, receptive field, the layers inside each block, and each block's equations, in general form and with real numbers from your image. YOLOv5, v8, 11, 12 and 26 are built in; with the helper, any model of your Ultralytics: YOLOv3 to YOLO26 and RT-DETR, in their detection, segmentation, pose, OBB and classification versions.
- **Watch the kernel**: see a convolution slide over the image and build the next feature map, with the model's real weights.
- **Change the network**: swap, insert and delete blocks, add neck and attention modules, replace the backbone with ResNet, MobileNet, EfficientNet, ConvNeXt or any CNN, or add your own PyTorch module. Every change can be checked in Ultralytics.
- **Ablation ledger**: one change per variant, with its hypothesis and the results of every seed.
- **Images and trained models**: run your `best.pt` (or an ONNX export) on real images and see, for each object, the true box, the detected box, IoU, confidence and size in pixels. Pose keypoints and segmentation masks are drawn too.
- **Test sets and statistics**: mAP50 to mAP50-95 scored like pycocotools, several seeds with standard deviations and Welch tests, and paper-style figures.
- **Reports** in LaTeX and Markdown.
- **Learn mode** for students and teaching: every block explained in plain words, a dictionary of terms, the play-through and the kernel view, without equations or editing. Light and dark colours.

## Start

1. Download the repository (green **Code** button, then **Download ZIP**) and unpack it.
2. Open `index.html` in Chrome, Edge or Firefox. That is all for exploring and changing networks and running models on images.
3. For live checks, training and testing, start the Python helper (Python 3.9 or later, with Ultralytics and PyTorch installed):

```bash
pip install ultralytics
python bench_server.py
```

The helper opens YOLOscope in your browser. On a GPU server, start it with `--no-browser` and reach it through an SSH tunnel; see `HELPER.txt` and chapter 3 of the manual.

## Manual

The full user manual, for beginners to advanced users, is in [`docs/user-manual.pdf`](docs/user-manual.pdf) (also as [Word](docs/user-manual.docx)).

## Repository layout

| Path | What it is |
|---|---|
| `index.html` and the files beside it | YOLOscope, ready to open |
| `bench_server.py`, `bench_worker.py`, `probe_backbone.py`, `HELPER.txt` | The Python helper |
| `src/` | The sources the page is built from (`src/build.sh`), and the engine tests (`node src/t1.js`) |
| `docs/` | The user manual |
| `licenses/`, `THIRD_PARTY_NOTICES.md` | Licences of the bundled libraries |

## How to cite

If YOLOscope helps your work, please cite it. GitHub shows the citation under **Cite this repository**.

> Assad, S. (2026). *YOLOscope* (Version 1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25767726

## Use of AI

YOLOscope and its manual were developed with the help of Claude, an AI assistant made by Anthropic, under the author's direction. The author designed and tested the tool and checked its numbers against Ultralytics and pycocotools. See the statement in the manual.

## Licence

AGPL-3.0, the same licence as Ultralytics, whose model files and training code YOLOscope builds on. See [`LICENSE`](LICENSE). The bundled libraries keep their own MIT licences; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Author

Sami Assad, School of Electrical and Electronic Engineering, Universiti Sains Malaysia, and Department of Electrical and Electronics Engineering, Australian University, Kuwait. ORCID [0009-0002-5076-4159](https://orcid.org/0009-0002-5076-4159).
