"""Measures a trained model: mAP from Ultralytics, and AP for small, medium and large defects from COCO evaluation.

    python evaluate.py --weights runs/x/weights/best.pt --data my_dataset.yaml --imgsz 640

Size classes use COCO's limits (32 x 32 and 96 x 96 pixels). They are reported twice: in original image pixels, which is
the COCO standard, and in network input pixels, which shows what the network really sees on large photos.
"""
import argparse
import contextlib
import io
import json
import shutil
from pathlib import Path

import register  # noqa: F401
import numpy as np
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset, img2label_paths


def images_of(split):
    out = []
    for s in split if isinstance(split, list) else [split]:
        s = Path(s)
        if s.is_dir():
            out += [x for x in sorted(s.rglob("*")) if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}]
        else:
            out += [Path(x) if Path(x).is_absolute() else s.parent / x for x in s.read_text().split()]
    return out


def ap_by_size(truth, found, names):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt, anns = COCO(), []
    for i, rows in enumerate(truth):
        for c, x, y, w, h in rows:
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(c), "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    gt.dataset = {"images": [{"id": i} for i in range(len(truth))], "annotations": anns, "categories": [{"id": int(k), "name": str(v)} for k, v in names.items()]}
    areas = np.array([a["area"] for a in anns])
    counts = {"n_s": int((areas < 1024).sum()), "n_m": int(((areas >= 1024) & (areas < 9216)).sum()), "n_l": int((areas >= 9216).sum())} if anns else {"n_s": 0, "n_m": 0, "n_l": 0}
    if not anns or not found:
        return {"ap_s": 0.0 if counts["n_s"] else None, "ap_m": 0.0 if counts["n_m"] else None, "ap_l": 0.0 if counts["n_l"] else None, **counts}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        e = COCOeval(gt, gt.loadRes(found), "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    s, m, l = (float(v) if v >= 0 else None for v in e.stats[3:6])
    return {"ap_s": s, "ap_m": m, "ap_l": l, **counts}


def evaluate(weights, data, imgsz=640):
    model = YOLO(str(weights))
    v = model.val(data=data, imgsz=imgsz, plots=False, verbose=False)
    out = {"map50": float(v.box.map50), "map5095": float(v.box.map), "imgsz": imgsz}
    try:
        import pycocotools  # noqa: F401
    except ImportError:
        print("pycocotools is missing, so AP by size is left out: pip install pycocotools")
        return out
    d = check_det_dataset(data)
    files = images_of(d["val"])
    labels = img2label_paths([str(f) for f in files])
    truth, found, truth_in, found_in = [], [], [], []
    for i, (f, l) in enumerate(zip(files, labels)):
        r = YOLO.predict(model, str(f), imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, verbose=False)[0]
        h, w = r.orig_shape
        k = imgsz / max(h, w)
        rows = []
        if Path(l).exists():
            for line in Path(l).read_text().splitlines():
                t = [float(z) for z in line.split()]
                if len(t) == 5:
                    c, x, y, bw, bh = t
                elif len(t) > 6:  # polygon: use its box
                    c, xs, ys = t[0], t[1::2], t[2::2]
                    x, y, bw, bh = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)
                else:
                    continue
                rows.append([c, (x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h])
        truth.append(rows)
        truth_in.append([[c, *(z * k for z in b)] for c, *b in rows])
        for (x0, y0, x1, y1), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            b = [x0, y0, x1 - x0, y1 - y0]
            found.append({"image_id": i, "category_id": int(c), "bbox": b, "score": s})
            found_in.append({"image_id": i, "category_id": int(c), "bbox": [z * k for z in b], "score": s})
    out["original"] = ap_by_size(truth, found, d["names"])
    out["input"] = ap_by_size(truth_in, found_in, d["names"])
    return out


def read_rows(label, w, h):
    """The boxes of one YOLO label file, in pixels: class, x, y, width, height."""
    rows = []
    if Path(label).exists():
        for line in Path(label).read_text().splitlines():
            t = [float(z) for z in line.split()]
            if len(t) == 5:
                c, x, y, bw, bh = t
            elif len(t) > 6:
                c, xs, ys = t[0], t[1::2], t[2::2]
                x, y, bw, bh = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)
            else:
                continue
            rows.append([int(c), (x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h])
    return rows


def test_files(weights, data, out, truth_file, imgsz=640):
    """The test split as YOLOscope reads it: predictions as "yolo val save_json=True" writes them, and the labels in COCO form.

    Uses the "test" split of the dataset, or "val" if it has none. Returns the split that was used.
    """
    from PIL import Image

    d = check_det_dataset(data)
    split = "test" if d.get("test") else "val"
    model = YOLO(str(weights))
    v = model.val(data=data, split=split, imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, save_json=True, plots=False, verbose=False)
    shutil.copy(Path(v.save_dir) / "predictions.json", out)
    if not Path(truth_file).exists():
        files = images_of(d[split])
        labels = img2label_paths([str(f) for f in files])
        images, anns = [], []
        for f, l in zip(files, labels):
            with Image.open(f) as im:
                w, h = im.size
            key = int(f.stem) if f.stem.isnumeric() else f.stem  # the image_id that Ultralytics writes
            images.append({"id": key, "file_name": f.name, "width": w, "height": h})
            for c, x, y, bw, bh in read_rows(l, w, h):
                anns.append({"id": len(anns) + 1, "image_id": key, "category_id": c, "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
        cats = [{"id": int(k), "name": str(n)} for k, n in d["names"].items()]
        Path(truth_file).write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}), encoding="utf-8")
    return split


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    print(json.dumps(evaluate(a.weights, a.data, a.imgsz), indent=1))
