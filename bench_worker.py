"""Runs PyTorch and Ultralytics work for bench_server.py. Started by the server with its working folder set to a training
pack (bench_modules.py, register.py and the model files), so that YOLOscope modules are known. Reads one JSON request per
line on stdin and writes one JSON answer per line. Anything else that is printed goes to stderr.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("BENCH_PRETRAINED", "0")  # sizes and costs do not need ImageNet weights
PROTO, sys.stdout = sys.stdout, sys.stderr  # user code may print: keep the answer channel clean
sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

import register  # noqa: E402,F401  (must come before a model is built)
from ultralytics.nn.tasks import DetectionModel  # noqa: E402

try:
    from ultralytics.utils.torch_utils import _profile_flops
except ImportError:  # an older Ultralytics

    def _profile_flops(model, x):
        import copy

        import thop

        return 0, thop.profile(copy.deepcopy(model), inputs=[x], verbose=False)[0] / 1e9 * 2


def shape_of(y):
    if isinstance(y, dict):
        y = [v for v in y.values() if torch.is_tensor(v) or isinstance(v, (list, tuple))]
    if isinstance(y, (list, tuple)):
        return [shape_of(t) for t in y]
    return list(y.shape[1:]) if torch.is_tensor(y) else None


def make_model(path, scale=None):
    """The network that Ultralytics would build from this file, for any task: detect, segment, pose, obb, classify and more."""
    from ultralytics.nn import tasks

    d = tasks.yaml_model_load(str(path))
    if scale:
        d["scale"] = scale
    heads = {str(r[2]) for r in d.get("head", [])}
    name = Path(path).name.lower()
    if "RTDETRDecoder" in heads:
        cls = tasks.RTDETRDetectionModel
    elif heads & {"WorldDetect"}:
        cls = tasks.WorldModel
    elif heads & {"YOLOESegment", "YOLOESegment26"}:
        cls = tasks.YOLOESegModel
    elif heads & {"YOLOEDetect"}:
        cls = tasks.YOLOEModel
    else:
        from ultralytics.models.yolo.model import YOLO

        task = tasks.guess_model_task(d)
        cls = YOLO.task_map.fget(None).get(task, {}).get("model", DetectionModel)
    ch = d.get("channels", d.get("ch", 3)) or 3
    return cls(d, ch=ch, verbose=False), name, int(ch)


def build(req):
    """Builds the network as Ultralytics does and measures it."""
    path = Path(req["yaml"]).resolve()
    if Path.cwd() not in path.parents:
        raise ValueError("the model file must be inside the pack")
    imgsz = int(req.get("imgsz", 640))
    t0 = time.time()
    model = make_model(path)[0].eval()
    shapes = {}
    hooks = [m.register_forward_hook(lambda m, _, y: shapes.__setitem__(m.i, shape_of(y))) for m in model.model[:-1]]
    image = torch.zeros(1, 3, imgsz, imgsz)
    with torch.no_grad():
        model(image)
    for h in hooks:
        h.remove()
    try:
        gflops = float(_profile_flops(model, image)[1])
    except Exception:  # thop is missing or cannot count a layer
        gflops = None
    layers = [{"params": int(sum(p.numel() for p in m.parameters())), "shape": shapes.get(i), "type": type(m).__name__} for i, m in enumerate(model.model)]
    return {"params": int(sum(p.numel() for p in model.parameters())), "gflops": gflops, "strides": [float(s) for s in model.stride], "layers": layers, "seconds": round(time.time() - t0, 2)}


def measure(req):
    """Every block of a model, as Ultralytics builds it: inputs, outputs, parameters, cost, and the layers inside the blocks asked for."""
    import copy

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from probe_backbone import compact, run_trace

    path = Path(req["yaml"]).resolve()
    if Path.cwd() not in path.parents:
        raise ValueError("the model file must be inside the pack")
    imgsz, want = int(req.get("imgsz", 640)), set(int(i) for i in req.get("trace", []))
    t0 = time.time()
    model, name, ch = make_model(path, req.get("scale") or None)
    model = model.eval()
    seen = {}

    def hook(m, args, y):
        seen[m.i] = (args, y)

    hooks = [m.register_forward_hook(hook) for m in model.model]
    image = torch.zeros(1, ch, imgsz, imgsz)
    with torch.no_grad():
        model(image)
    for h in hooks:
        h.remove()
    try:
        import thop
    except ImportError:
        thop = None
    layers, last = [], len(model.model) - 1
    for i, m in enumerate(model.model):
        args, y = seen.get(i, (None, None))
        x = args[0] if args else None
        row = {"i": i, "type": type(m).__name__, "params": int(sum(p.numel() for p in m.parameters())), "ins": shape_of(x), "out": shape_of(y), "macs": None}
        if x is not None and thop is not None:
            try:
                q = copy.deepcopy(m)
                row["macs"] = float(thop.profile(q, inputs=tuple(copy.copy(a) if isinstance(a, list) else a for a in args), verbose=False)[0])
            except Exception:
                pass
        if i in want and x is not None:
            q = copy.deepcopy(m).train(i == last)  # heads trace in training form: no box decoding with data-dependent steps
            for v in q.modules():
                if isinstance(v, torch.nn.BatchNorm2d):
                    v.eval()
            try:
                with torch.no_grad():
                    nodes, rets = run_trace(q, tuple(copy.copy(a) if isinstance(a, list) else a for a in args) if len(args) > 1 else copy.copy(x) if isinstance(x, list) else x)
                why = None
            except Exception as e:
                nodes, rets, why = None, [], f"{type(e).__name__}: {str(e)[:160]}"
            if nodes:
                graph, alias = compact(nodes)
                ends = [alias.get(r, r) for r in rets]
                ok = {d["id"] for d in graph}
                ends = [e for e in ends if e in ok]
                for d in graph:
                    if not (isinstance(d["out"], list) and len(d["out"]) == 3 and all(isinstance(v, int) and v > 0 for v in d["out"])):
                        d["out"] = None
                if ends:
                    row["graph"] = [[d["id"], d["kind"] if d["kind"] in KINDS else "other", d["from"], d["out"], int(d.get("params", 0)), d.get("layer", ""), {k: d[k] for k in ("c1", "c2", "k", "s", "p", "g", "d", "bias", "act", "name") if k in d}] for d in graph]
                    row["ends"] = ends
                else:
                    row["why"] = "its result could not be found in the trace"
            else:
                row["why"] = why
        layers.append(row)
    strides = model.stride.tolist() if torch.is_tensor(getattr(model, "stride", None)) else []
    return {"task": getattr(model, "task", None) or type(model).__name__, "model": type(model).__name__, "file": name, "scale": req.get("scale") or "", "imgsz": imgsz, "channels": ch,
            "params": int(sum(p.numel() for p in model.parameters())), "strides": [float(s) for s in strides], "layers": layers, "seconds": round(time.time() - t0, 2)}


KINDS = ("conv", "bn", "ln", "linear", "act", "maxpool", "avgpool", "mean", "add", "mul", "cat", "weight", "other")


def export(req):
    """Turns a trained .pt file into an ONNX file that the browser can run."""
    import inspect

    from ultralytics import YOLO

    if "dynamo" in inspect.signature(torch.onnx.export).parameters and not getattr(torch.onnx.export, "bench", False):
        plain = torch.onnx.export  # an older Ultralytics with a new PyTorch would use the new exporter, which needs onnxscript

        def export_plain(*a, **k):
            k.setdefault("dynamo", False)
            return plain(*a, **k)

        export_plain.bench = True
        torch.onnx.export = export_plain
    model = YOLO(req["weights"])
    if model.task != "detect":
        raise ValueError(f"this model does {model.task}, YOLOscope reads detection models")
    out = model.export(format="onnx", imgsz=int(req.get("imgsz", 640)), opset=12, simplify=False, dynamic=False, half=False, verbose=False)
    return {"onnx": str(Path(out).resolve()), "names": {int(k): str(v) for k, v in model.names.items()}}


def main():
    import ultralytics

    PROTO.write(json.dumps({"ready": True, "ultralytics": ultralytics.__version__}) + "\n")
    PROTO.flush()
    for line in sys.stdin:
        try:
            req = json.loads(line)
            answer = {"ok": True, **{"build": build, "measure": measure, "export": export}[req["do"]](req)}
        except Exception as e:  # report the error of this request and stay alive for the next
            answer = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
        PROTO.write(json.dumps(answer) + "\n")
        PROTO.flush()


if __name__ == "__main__":
    main()
