"""Measures any CNN so that YOLOscope can use it as a backbone.

    python probe_backbone.py resnet50                    # a torchvision model
    python probe_backbone.py timm:efficientnetv2_s       # a timm model (pip install timm)
    python probe_backbone.py my_backbone.py:MyNet        # your own class: MyNet() must return a list of feature maps

It runs the network once on an empty image and writes backbone.json: every output it can give, with its channels,
stride, parameters and cost. Open that file in YOLOscope under Model, Replace backbone. No weights are downloaded.
Needs torch. For the cost in GFLOPs it also needs thop (pip install ultralytics-thop), which Ultralytics installs.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn


def children(net):
    """The top-level layers, as Ultralytics unwraps a torchvision model: a leading Sequential is opened."""
    layers = list(net.named_children())
    if layers and isinstance(layers[0][1], nn.Sequential):
        first = layers[0][0]
        layers = [(f"{first}.{k}", v) for k, v in layers[0][1].named_children()] + layers[1:]
    return layers


def params(m):
    return sum(p.numel() for p in m.parameters())


def macs(m, x):
    """Multiply-accumulates as thop counts them, which is what Ultralytics reports. None without thop."""
    try:
        import thop
    except ImportError:
        return None
    return float(thop.profile(m, inputs=[x], verbose=False)[0])


# --- the layers inside the network, traced as it runs ---
LEAVES = (nn.Conv2d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm, nn.Linear, nn.ReLU, nn.ReLU6, nn.SiLU, nn.Hardswish, nn.Hardsigmoid, nn.GELU,
          nn.Sigmoid, nn.Mish, nn.LeakyReLU, nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.Dropout, nn.Identity, nn.Upsample)
ACTS = {"ReLU": "ReLU", "ReLU6": "ReLU6", "SiLU": "SiLU", "Hardswish": "Hardswish", "Hardsigmoid": "Hardsigmoid", "GELU": "GELU", "Sigmoid": "Sigmoid", "Mish": "Mish", "LeakyReLU": "LeakyReLU"}
FUNCS = {"add": "add", "iadd": "add", "mul": "mul", "imul": "mul", "cat": "cat", "relu": "ReLU", "silu": "SiLU", "sigmoid": "Sigmoid", "hardsigmoid": "Hardsigmoid", "hardswish": "Hardswish", "gelu": "GELU",
         "adaptive_avg_pool2d": "mean", "mean": "mean", "permute": "reorder", "flatten": "reorder", "reshape": "reorder", "view": "reorder", "transpose": "reorder", "contiguous": "reorder", "getitem": "reorder"}


def trace(net, x, prefix=""):
    """The layers of net as a graph: each node with its kind, inputs, output size and settings. None if it cannot be traced."""
    import torch.fx as fx
    from torch.fx.passes.shape_prop import ShapeProp

    class Tracer(fx.Tracer):
        def is_leaf_module(self, m, name):
            return isinstance(m, LEAVES) or type(m).__name__ in ("StochasticDepth", "DropPath", "LayerNorm2d", "Permute") or super().is_leaf_module(m, name)

    if isinstance(net, LEAVES) or type(net).__name__ in ("StochasticDepth", "DropPath", "LayerNorm2d", "Permute"):  # one layer alone: trace it as a list of one
        nodes, why = trace(nn.Sequential(net), x, prefix)
        for d in nodes or []:
            d["layer"] = d["layer"][: -len(".0")] if d["layer"].endswith(".0") else d["layer"]
        return nodes, why
    try:
        gm = fx.GraphModule(net, Tracer().trace(net))
        ShapeProp(gm).propagate(x)
    except Exception as e:  # data-dependent control flow, or a layer that fx cannot follow
        return None, f"{type(e).__name__}: {str(e)[:160]}"
    nodes, ids = [], {}
    for n in gm.graph.nodes:
        meta = n.meta.get("tensor_meta")
        shape = list(meta.shape[1:]) if meta is not None and hasattr(meta, "shape") else None
        ins = [ids[a.name] for a in n.all_input_nodes if a.name in ids]
        if n.op == "placeholder":
            ids[n.name] = "in"
            continue
        if n.op == "output":
            flat = []
            def walk(v):
                if isinstance(v, (list, tuple)):
                    for q in v:
                        walk(q)
                elif isinstance(v, dict):
                    for q in v.values():
                        walk(q)
                elif hasattr(v, "name") and v.name in ids:
                    flat.append(ids[v.name])
            walk(n.args[0])
            trace.returns = flat
            continue
        d = {"id": f"t{len(nodes)}", "from": ins or ["in"], "out": shape, "layer": (prefix + n.target) if n.op == "call_module" else ""}
        if n.op == "call_module":
            m = gm.get_submodule(n.target)
            t = type(m).__name__
            d["params"] = sum(p.numel() for p in m.parameters(recurse=False)) if not isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)) else sum(p.numel() for p in m.parameters())
            if isinstance(m, nn.Conv2d):
                d.update(kind="conv", c1=m.in_channels, c2=m.out_channels, k=m.kernel_size[0], s=m.stride[0], p=m.padding[0] if isinstance(m.padding, tuple) else 0, g=m.groups, d=m.dilation[0], bias=m.bias is not None)
            elif isinstance(m, nn.BatchNorm2d):
                d["kind"] = "bn"
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)) or t == "LayerNorm2d":
                d["kind"] = "ln"
            elif isinstance(m, nn.Linear):
                d.update(kind="linear", c1=m.in_features, c2=m.out_features, bias=m.bias is not None)
            elif t in ACTS:
                d.update(kind="act", act=ACTS[t])
            elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
                k, s = m.kernel_size, m.stride
                d.update(kind="maxpool" if isinstance(m, nn.MaxPool2d) else "avgpool", k=k if isinstance(k, int) else k[0], s=s if isinstance(s, int) else s[0], p=m.padding if isinstance(m.padding, int) else m.padding[0])
            elif isinstance(m, nn.AdaptiveAvgPool2d):
                d["kind"] = "mean"
            elif isinstance(m, (nn.Dropout, nn.Identity)) or t in ("StochasticDepth", "DropPath"):
                d["kind"] = "skip"
            elif t == "Permute":
                d.update(kind="reorder", perm=list(m.dims))
            else:
                d.update(kind="other", name=t)
        elif n.op == "call_function" or n.op == "call_method":
            name = getattr(n.target, "__name__", str(n.target))
            d.update(kind=FUNCS.get(name, "other"), name=name, params=0)
            if name == "permute":
                dims = n.args[1] if len(n.args) == 2 and isinstance(n.args[1], (list, tuple)) else n.args[1:]
                d["perm"] = [int(v) for v in dims]
            if d["kind"] in ("ReLU", "SiLU", "Sigmoid", "Hardsigmoid", "Hardswish", "GELU"):
                d.update(kind="act", act=d["kind"])
        elif n.op == "get_attr":
            w = gm
            for part in n.target.split("."):
                w = getattr(w, part)
            d.update(kind="weight", params=int(w.numel()) if hasattr(w, "numel") else 0, layer=prefix + n.target)
            d["from"] = []
        else:
            continue
        ids[n.name] = d["id"]
        nodes.append(d)
    return nodes, None


FN = {"cat": "cat", "concat": "cat", "stack": "cat", "add": "add", "__add__": "add", "__radd__": "add", "__iadd__": "add", "add_": "add", "sub": "add", "__sub__": "add", "__rsub__": "add",
      "mul": "mul", "__mul__": "mul", "__rmul__": "mul", "mul_": "mul", "__imul__": "mul", "div": "mul", "__truediv__": "mul",
      "chunk": "reorder", "split": "reorder", "__getitem__": "reorder", "view": "reorder", "reshape": "reorder", "permute": "reorder", "transpose": "reorder", "flatten": "reorder",
      "contiguous": "reorder", "unflatten": "reorder", "squeeze": "reorder", "unsqueeze": "reorder", "expand": "reorder", "repeat": "reorder", "unbind": "reorder", "clone": "reorder", "to": "reorder", "type_as": "reorder", "float": "reorder",
      "sigmoid": "Sigmoid", "silu": "SiLU", "relu": "ReLU", "gelu": "GELU", "softmax": "other", "matmul": "other", "__matmul__": "other", "bmm": "other",
      "adaptive_avg_pool2d": "mean", "mean": "mean", "max_pool2d": "maxpool", "interpolate": "other", "conv2d": "other", "linear": "other", "layer_norm": "ln"}



def run_trace(net, x, prefix=""):
    """The layers of net as it really runs on x: leaf layers through hooks, tensor functions through a TorchFunctionMode.
    Works where torch.fx fails (loops, chunk, data-dependent steps). Returns (nodes, returns) in the trace() format."""
    from torch.overrides import TorchFunctionMode

    nodes, owner, keep, depth, stack = [], {}, [], [0], []
    names = {}
    for n, m in net.named_modules(remove_duplicate=False):
        names.setdefault(m, []).append(n)

    def name_of(m):  # a layer shared by several blocks, such as Ultralytics' one SiLU, is named after the block that calls it
        opts, parent = names.get(m, [""]), stack[-1] if stack else ""
        return next((n for n in opts if parent and n.startswith(parent + ".") and "." not in n[len(parent) + 1:]), next((n for n in opts if n.startswith(parent + ".")), opts[0]))

    def enter(m, args):
        stack.append(name_of(m))

    def leave(m, args, y):
        stack.pop()

    def src(args):
        out = []
        def walk(v):
            if isinstance(v, (list, tuple)):
                for q in v: walk(q)
            elif isinstance(v, dict):
                for q in v.values(): walk(q)
            elif torch.is_tensor(v) and not isinstance(v, nn.Parameter) and id(v) in owner and owner[id(v)] not in out:
                out.append(owner[id(v)])
        walk(args)
        return out

    def mark(y, nid):
        if torch.is_tensor(y):
            owner[id(y)] = nid; keep.append(y)
        elif isinstance(y, (list, tuple)):
            for q in y: mark(q, nid)
        elif isinstance(y, dict):
            for q in y.values(): mark(q, nid)

    def shape(y):
        return list(y.shape[1:]) if torch.is_tensor(y) and y.dim() >= 1 else None

    def add(d, y):
        d["id"] = f"t{len(nodes)}"; d.setdefault("params", 0)
        if not d["from"]: d["from"] = ["in"]
        d["out"] = shape(y if torch.is_tensor(y) else (y[0] if isinstance(y, (list, tuple)) and y and torch.is_tensor(y[0]) else None))
        nodes.append(d); mark(y, d["id"])

    def pre(m, args):
        depth[0] += 1
        if depth[0] == 1:
            pre.name = name_of(m)

    def post(m, args, y):
        depth[0] -= 1
        if depth[0]: return
        t, layer = type(m).__name__, prefix + pre.name
        d = {"from": src(args), "layer": layer, "params": sum(p.numel() for p in m.parameters())}
        if isinstance(m, nn.Conv2d):
            d.update(kind="conv", c1=m.in_channels, c2=m.out_channels, k=m.kernel_size[0], s=m.stride[0], p=m.padding[0] if isinstance(m.padding, tuple) else 0, g=m.groups, d=m.dilation[0], bias=m.bias is not None)
        elif isinstance(m, nn.BatchNorm2d): d["kind"] = "bn"
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)) or t == "LayerNorm2d": d["kind"] = "ln"
        elif isinstance(m, nn.Linear): d.update(kind="linear", c1=m.in_features, c2=m.out_features, bias=m.bias is not None)
        elif t in ACTS: d.update(kind="act", act=ACTS[t])
        elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
            k, s = m.kernel_size, m.stride
            d.update(kind="maxpool" if isinstance(m, nn.MaxPool2d) else "avgpool", k=k if isinstance(k, int) else k[0], s=s if isinstance(s, int) else s[0], p=m.padding if isinstance(m.padding, int) else m.padding[0])
        elif isinstance(m, nn.AdaptiveAvgPool2d): d["kind"] = "mean"
        elif isinstance(m, (nn.Dropout, nn.Identity)) or t in ("StochasticDepth", "DropPath"): d["kind"] = "skip"
        else: d.update(kind="other", name=t)
        add(d, y)

    class Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            y = func(*args, **(kwargs or {}))
            if depth[0]: return y
            name = getattr(func, "__name__", "")
            kind = FN.get(name)
            if kind is None or not (torch.is_tensor(y) or (isinstance(y, (list, tuple)) and y and all(torch.is_tensor(q) for q in y))): return y
            f = src(args)
            if not f: return y   # works only on constants, such as anchors
            d = {"from": f, "layer": "", "kind": kind, "name": name}
            if kind in ("Sigmoid", "SiLU", "ReLU", "GELU"): d.update(kind="act", act=kind)
            add(d, y)
            return y

    leaves = [m for m in net.modules() if isinstance(m, LEAVES) or type(m).__name__ in ("StochasticDepth", "DropPath", "LayerNorm2d", "Permute") or not list(m.children())]
    leaves = [m for m in leaves if m is not net or not list(net.children())] or [net]
    inner = [m for m in net.modules() if m not in leaves and m is not net]
    hooks = [h for m in inner for h in (m.register_forward_pre_hook(enter), m.register_forward_hook(leave))]
    hooks += [h for m in leaves for h in (m.register_forward_pre_hook(pre), m.register_forward_hook(post))]
    mark(x, "in")
    try:
        with Mode():
            y = net(*x) if isinstance(x, tuple) else net(x)  # a tuple holds several arguments, such as a map and text features
    finally:
        for h in hooks: h.remove()
    rets = []
    def walk(v):
        if torch.is_tensor(v):
            if id(v) in owner and owner[id(v)] != "in" and owner[id(v)] not in rets: rets.append(owner[id(v)])
        elif isinstance(v, (list, tuple)):
            for q in v: walk(q)
        elif isinstance(v, dict):
            for q in v.values(): walk(q)
    walk(y)
    return nodes, rets


def compact(nodes):
    """Drops steps that only pass the map on unchanged, and links their readers to what came before."""
    alias, out, last = {}, [], {"in": False}  # last: True where the map is channels-last after a permute
    for d in nodes:
        cl = last.get(d["from"][0], False) if d["from"] else False
        d["from"] = [alias.get(f, f) for f in d["from"]]
        if d.get("perm") == [0, 2, 3, 1]:
            cl = True
        elif d.get("perm") == [0, 3, 1, 2]:
            cl = False
        last[d["id"]] = cl
        if cl and d["out"] and len(d["out"]) == 3:
            d["out"] = [d["out"][2], d["out"][0], d["out"][1]]  # shown as channels, height, width like every other map
        if d["kind"] in ("skip", "reorder") and len(d["from"]) == 1:
            alias[d["id"]] = d["from"][0]
            last[d["id"]] = cl
            continue
        out.append(d)
    return out, alias


def maps_of(y):
    y = list(y.values()) if isinstance(y, dict) else list(y) if isinstance(y, (list, tuple)) else [y]
    if not y or not all(torch.is_tensor(t) and t.dim() == 4 and t.shape[2] == t.shape[3] for t in y):
        raise SystemExit("The network must return feature maps in the order batch, channels, height, width: one map, or a list of them.")
    return y


def probe_torchvision(name, x):
    import torchvision

    net = torchvision.models.get_model(name, weights=None).eval()
    out, p, m, known, graph, why, start = [], 0, 0.0, True, [], None, "in"
    for tap, (layer_name, layer) in enumerate(children(net)):
        try:
            cost = macs(layer, x)
            y = layer(x)
        except Exception:
            break  # the classifier part: it does not take a feature map
        if not torch.is_tensor(y) or y.dim() != 4 or y.shape[2] != y.shape[3] or (y.shape[2] == 1 and x.shape[2] > 1):
            break  # the global pooling, or a map that is not channels-first: what follows is not a CNN feature map
        p += params(layer)
        known = known and cost is not None
        m += cost or 0.0
        if graph is not None:
            nodes, why = trace(layer, x, layer_name + ".")
            if nodes is None:
                graph = None
            else:
                rename = {d["id"]: f"t{len(graph) + k}" for k, d in enumerate(nodes)}
                for d in nodes:
                    d["id"], d["from"] = rename[d["id"]], [start if f == "in" else rename.get(f, f) for f in d["from"]]
                    d["tap"] = tap
                graph += nodes
                start = graph[-1]["id"] if nodes else start
        out.append({"tap": tap, "layer": layer_name, "c": y.shape[1], "h": y.shape[2], "w": y.shape[3], "params": p, "macs": m if known else None, "end": start})
        x = y
    if not out:
        raise SystemExit(f"{name} is not a plain chain of CNN layers, so its maps cannot be read this way. Try the timm version: timm:NAME")
    return out, f"torchvision {torchvision.__version__}", graph, why


def probe_timm(name, x):
    import timm

    full = timm.create_model(name, features_only=True, pretrained=False).eval()
    info = full.feature_info
    out = []
    for tap in range(len(info.channels())):
        net = timm.create_model(name, features_only=True, pretrained=False, out_indices=(tap,)).eval()
        y = maps_of(net(x))[0]
        out.append({"tap": tap, "layer": str(info.module_name()[tap]), "c": y.shape[1], "h": y.shape[2], "w": y.shape[3], "params": params(net), "macs": macs(net, x)})
    graph, why = trace(full, x)
    if graph is not None:  # where each feature ends: the step whose output is that feature map, in order
        sizes = [(o["c"], o["h"], o["w"]) for o in out]
        found = {}
        rets = getattr(trace, "returns", [])
        for k, size in enumerate(sizes):  # the maps the network returns, in order
            found[k] = rets[k] if k < len(rets) else None
        if any(v is None for v in found.values()):
            graph, why = None, "the feature maps could not be found in the trace"
        else:
            for k, o in enumerate(out):
                o["end"] = found[k]
    return out, f"timm {timm.__version__}", graph, why


def probe_file(spec, x):
    path, _, cls = spec.partition(":")
    path = Path(path).resolve()
    if not path.is_file() or not cls:
        raise SystemExit("Write the file and the class, such as my_backbone.py:MyNet")
    sys.path.insert(0, str(path.parent))
    net = getattr(importlib.import_module(path.stem), cls)().eval()
    p, m = params(net), macs(net, x)
    out = [{"tap": tap, "layer": f"output {tap}", "c": y.shape[1], "h": y.shape[2], "w": y.shape[3], "params": p, "macs": m} for tap, y in enumerate(maps_of(net(x)))]
    graph, why = trace(net, x)
    if graph is not None:
        rets = getattr(trace, "returns", [])
        for k, o in enumerate(out):
            o["end"] = rets[k] if k < len(rets) else None
        if any(o["end"] is None for o in out):
            graph, why = None, "the returned maps could not be found in the trace"
    return out, f"{path.stem}.{cls}", path.read_text(encoding="utf-8"), graph, why


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("backbone", help="resnet50, timm:NAME, or FILE.py:CLASS")
    a.add_argument("--size", type=int, default=640, help="image size for the measurement (default 640)")
    a.add_argument("--label", help="the name shown in YOLOscope")
    a.add_argument("--out", default="backbone.json")
    a.add_argument("--no-trace", action="store_true", help="do not record the layers inside the network")
    a = a.parse_args()
    x = torch.zeros(1, 3, a.size, a.size)
    code = None
    try:
        with torch.no_grad():
            if a.backbone.startswith("timm:"):
                kind, name = "timm", a.backbone[5:]
                outputs, library, graph, why = probe_timm(name, x)
            elif ".py:" in a.backbone:
                kind = "file"
                outputs, name, code, graph, why = probe_file(a.backbone, x)
                library = f"torch {torch.__version__}"
            else:
                kind, name = "torchvision", a.backbone.removeprefix("torchvision:")
                outputs, library, graph, why = probe_torchvision(name, x)
    except (AssertionError, RuntimeError, ValueError, TypeError) as e:
        raise SystemExit(
            f"{a.backbone} could not be built or run at {a.size} x {a.size}: {e}\n"
            "A backbone must accept any image size. Networks with a fixed input size, such as many transformers, do not."
        ) from None
    for o in outputs:
        o["stride"] = a.size / o.pop("h")
        o.pop("w")
    data = {"schema": "bench-backbone", "version": 1, "kind": kind, "name": name, "label": a.label or name, "input": a.size, "library": library, "outputs": outputs}
    if code is not None:
        data["code"] = code
    if graph is not None and not a.no_trace:
        graph, alias = compact(graph)
        for o in outputs:  # an output that ended on a dropped step ends on the step before it
            o["end"] = alias.get(o.get("end"), o.get("end"))
        data["graph"] = [[d["id"], d["kind"], d["from"], d["out"], d.get("params", 0), d.get("layer", ""), {k: d[k] for k in ("c1", "c2", "k", "s", "p", "g", "d", "bias", "act", "name") if k in d}] for d in graph]
    elif why:
        print(f"Note: the layers inside could not be recorded ({why}). YOLOscope shows this backbone as one block.")
    for o in outputs:
        if "end" in o and (graph is None or a.no_trace):
            o.pop("end")
    Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"{data['label']} ({library}), measured at {a.size} x {a.size}:")
    for o in outputs:
        cost = f"{o['macs'] * 2 / 1e9:8.2f} GFLOPs" if o["macs"] is not None else "   cost unknown (no thop)"
        print(f"  output {o['tap']:>2}  {o['layer']:<18} {o['c']:>5} channels  stride {o['stride']:<5g} {o['params']:>12,} parameters {cost}")
    missing = [s for s in (8, 16, 32) if s not in {o["stride"] for o in outputs}]
    if missing:
        hint = " The timm version often gives them: timm:NAME" if kind == "torchvision" else ""
        print(f"Note: no output has stride {', '.join(map(str, missing))}. A usual YOLO neck reads strides 8, 16 and 32.{hint}")
    print(f"Saved {a.out}. Open it in YOLOscope: Model, Replace backbone.")


if __name__ == "__main__":
    main()
