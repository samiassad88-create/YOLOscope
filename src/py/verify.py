"""Builds every model in models/ and compares it with the numbers shown by YOLOscope.

    python verify.py

Exit code 0 means every check passed.
"""
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("BENCH_PRETRAINED", "0")  # sizes and costs do not need the ImageNet weights of a swapped backbone

import torch
import register  # must come before the model is built
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER

try:
    from ultralytics.utils.torch_utils import _profile_flops
except ImportError:  # an older Ultralytics: the same count, taken from thop directly

    def _profile_flops(model, x):
        import copy

        import thop

        return 0, thop.profile(copy.deepcopy(model), inputs=[x], verbose=False)[0] / 1e9 * 2


LOGGER.setLevel(logging.ERROR)
HERE = Path(__file__).parent
failed = 0


def count(m):
    return sum(p.numel() for p in m.parameters())


for file in sorted((HERE / "models").glob("*.json")):
    info = json.loads(file.read_text(encoding="utf-8"))
    want, bad = info["expected"], []
    shapes, image = {}, torch.zeros(1, 3, 640, 640)
    try:
        model = DetectionModel(str(file.with_suffix(".yaml")), ch=3, verbose=False).eval()
        hooks = [m.register_forward_hook(lambda m, _, y: shapes.__setitem__(m.i, [list(t.shape[1:]) for t in y] if isinstance(y, (list, tuple)) else list(y.shape[1:]))) for m in model.model[:-1]]
        with torch.no_grad():
            model(image)
        for h in hooks:
            h.remove()
    except Exception as e:  # usually one of your own modules: say what went wrong and go on with the next network
        where = f" Blocks 0 to {max(shapes)} ran." if shapes else ""
        print(f"FAIL  {file.stem}: PyTorch cannot build or run it.\n      {type(e).__name__}: {e}{where}")
        if set(register.RULES) - {"Backbone", "Pick"}:
            print("      Check what your class receives, its output channels and its output size in YOLOscope.")
        failed += 1
        continue

    def check(name, got, expected, tolerance=0.0):
        same = got == expected if not tolerance else abs(got - expected) <= tolerance * max(abs(expected), 1e-9)
        if not same:
            bad.append(f"{name}: {got}, bench says {expected}")

    names = {type(m.act).__name__ for b in model.model if type(b).__name__ not in register.RULES for m in b.modules() if type(m).__name__ in {"Conv", "DWConv"} and type(m.act).__name__ not in {"Identity", "Hardswish"}}
    check("activation", sorted(names or {info["activation"]}), [info["activation"]])
    check("strides", [float(s) for s in model.stride], [float(s) for s in want["strides"]])
    for i, expected in enumerate(want["layer_shapes"]):
        check(f"output of block {i}", shapes.get(i), expected)
    if want["costs_known"]:
        check("parameters", count(model), want["params"])
        check("parameters per block", [int(m.np) for m in model.model], want["layer_params"])
        check("GFLOPs", _profile_flops(model, image)[1], want["gflops"], 0.001)
    else:
        own = [f"block {m.i} {type(m).__name__}: {m.np:,}" for m in model.model if type(m).__name__ in register.RULES and type(m).__name__ != "Pick"]
        bad or print(f"      Real cost: {_profile_flops(model, image)[1]:.3f} GFLOPs. Parameters of your modules: {'; '.join(own)}")
    print(f"{'FAIL' if bad else 'PASS'}  {file.stem}: {count(model):,} parameters", *bad, sep="\n      " if bad else "")
    failed += bool(bad)

print("\nAll models match YOLOscope." if not failed else f"\n{failed} model(s) differ.")
sys.exit(bool(failed))
