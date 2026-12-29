"""Trains the variants in models/ under identical settings, then measures each one.

    pip install ultralytics==8.4.263 pycocotools
    python verify.py                                      # always first
    python train.py --data my_dataset.yaml                # every variant, seeds 0 1 2
    python train.py --data my_dataset.yaml --only baseline --seeds 0

Settings come from train_args.yaml and are the same for every variant. Finished runs are skipped, so you can stop and
continue. Each run writes results/<variant>-seed<N>.json: open those files in YOLOscope. Use one GPU: with several,
Ultralytics starts new processes that do not know YOLOscope modules.
"""
import argparse
import copy
import json
from pathlib import Path

import torch.nn as nn
import register  # noqa: F401  (must come before the model is built)
import yaml
from ultralytics import YOLO

try:
    from ultralytics.nn.tasks import load_checkpoint
except ImportError:  # an older Ultralytics has the same function under another name
    from ultralytics.nn.tasks import attempt_load_one_weight as load_checkpoint

from evaluate import evaluate, test_files

HERE = Path(__file__).parent


def transfer(model, info, weights):
    """Load pretrained weights by layer identity instead of layer number.

    Ultralytics matches weights by position. An inserted block shifts every later block, so those would silently start
    from random weights and the comparison would be unfair. YOLOscope knows which block came from where.
    """
    source, _ = load_checkpoint(weights)
    donor = copy.deepcopy(source)
    donor.model = nn.Sequential(*(source.model[i] if i is not None else nn.Identity() for i in info["weights_from"]))
    own = {k: v.clone() for k, v in model.model.state_dict().items()}
    model.load(donor)
    if not model.ckpt:  # an older Ultralytics starts training from these weights only if a checkpoint is set
        model.ckpt = {"model": model.model}
    now = model.model.state_dict()
    moved = sum(1 for k in own if not own[k].equal(now[k]))
    print(f"Pretrained: {moved} of {len(own)} tensors filled from {weights}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dataset YAML in Ultralytics format")
    p.add_argument("--only", nargs="*", help="variant names, as in models/")
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--test", choices=["last", "best"], help="also write the predictions on the test split, from last.pt or best.pt, for the Test set page of YOLOscope")
    a = p.parse_args()
    settings = yaml.safe_load((HERE / "train_args.yaml").read_text(encoding="utf-8"))
    pretrained = settings.pop("pretrained", False)
    (HERE / "results").mkdir(exist_ok=True)
    files = [f for f in sorted((HERE / "models").glob("*.json")) if not a.only or f.stem in a.only]
    if not files:
        raise SystemExit("No such variant in models/.")
    for seed in a.seeds:
        for f in files:
            out = HERE / "results" / f"{f.stem}-seed{seed}.json"
            if out.exists():
                print(f"Skipping {out.stem}: already done")
                continue
            info = json.loads(f.read_text(encoding="utf-8"))
            model = YOLO(str(f.with_suffix(".yaml")), task="detect")
            if pretrained:
                if not info["pretrained"]:
                    raise SystemExit(f"{f.stem}: no stock weights fit this network. Set pretrained: False for all.")
                transfer(model, info, info["pretrained"])
            model.train(data=a.data, seed=seed, project=str(HERE / "runs"), name=out.stem, exist_ok=True, **settings)
            best = Path(model.trainer.best)
            result = evaluate(best, a.data, settings.get("imgsz", 640))
            result.update(schema="bench-result", variant=info["id"], name=info["name"], seed=seed, settings=settings, pretrained=bool(pretrained))
            if a.test:
                split = test_files(best.parent / f"{a.test}.pt", a.data, HERE / "results" / f"{out.stem}-test.json", HERE / "results" / "test-truth.json", settings.get("imgsz", 640))
                result.update(test_split=split, test_weights=f"{a.test}.pt")
                print(f"Saved the predictions on the {split} split, from {a.test}.pt")
            out.write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
