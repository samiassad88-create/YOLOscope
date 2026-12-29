"""Makes YOLOscope modules known to Ultralytics. Import this file before building or loading a model.

Ultralytics' parser knows only its own modules. For any other block it assumes one input and unchanged channels,
so a block that reads several maps fails. This adds one branch to parse_model, in memory only: no installed file changes.
"""
import inspect
import re
from math import ceil, floor  # noqa: F401  (used by RULES)

import ultralytics
import ultralytics.nn.tasks as tasks

import bench_modules

TESTED = "8.4.263"
NAMES = ["SEAttn", "ECAAttn", "CBAMAttn", "CoordAttn", "NeckFusion", "ShuffleStage", "GCNStage", "SAGEStage", "GATStage", "GraphFormerStage", "Backbone", "Pick"]  # BENCH_NAMES
ANCHOR = re.compile(r"^( +)else:\n +c2 = ch\[f\]\n", re.M)  # the last branch of the parser, at any indentation
# Your own modules: what the class receives, the output channels, and the output size
RULES = {}  # BENCH_RULES
# A Backbone reads the image and gives a list of maps. A Pick takes one of them: its first argument is the channel count.
RULES.update({"Backbone": ("none", None, "same"), "Pick": ("none", lambda c, a: a[0], "same")})
BRANCH = """elif m.__name__ in BENCH_RULES:
    args, c2 = bench_rule(d["backbone"] + d["head"], i, f, ch, args)
elif m in BENCH_MODULES:
    many = isinstance(f, list)
    c2 = ch[f[0]] if many else ch[f]
    if getattr(m, "scaled", False):  # output channels come first and follow the model scale, repeats go inside
        c2 = make_divisible(min(args[0], max_channels) * width, 8)
        args = [ch[f], c2, n, *args[1:]]
        n = 1
    else:
        args = [[ch[x] for x in f] if many else c2, *args]
"""


def is_list(rows, i):
    """True if block i gives a list of numbers instead of a map."""
    rule, f = RULES.get(rows[i][2]), rows[i][0]
    if not rule or rule[2] in ("half", "double"):
        return False
    f = f[0] if isinstance(f, list) else f
    source = i + f if f < 0 else f
    return rule[2] == "list" or (source >= 0 and is_list(rows, source))


def rule_for(rows, i, f, ch, args):
    """The arguments and the output channels of one of your own modules."""
    receives, out, _ = RULES[rows[i][2]]
    many = isinstance(f, list)
    inputs = f if many else [f]
    c = [ch[x] for x in inputs]
    c2 = int(out(c, args)) if out else c[0]
    maps = [k for k, x in zip(c, inputs) if not is_list(rows, i + x if x < 0 else x)] if i else c
    first = {"auto": [c if many else c[0]], "maps": [maps], "first": [c[0]], "io": [c[0], c2], "none": []}[receives]
    return [*first, *args], c2


def register():
    if hasattr(tasks, "BENCH_MODULES"):
        return
    source = inspect.getsource(tasks.parse_model)
    found = ANCHOR.findall(source)
    if len(found) != 1:
        raise RuntimeError(
            f"parse_model in Ultralytics {ultralytics.__version__} is not the version this was written for. "
            f"Install the tested one: pip install ultralytics=={TESTED}"
        )
    if ultralytics.__version__ != TESTED:
        print(f"Note: tested with Ultralytics {TESTED}, this is {ultralytics.__version__}.")
    classes = [getattr(bench_modules, n) for n in NAMES]
    for c in classes:
        if getattr(tasks, c.__name__, c) is not c:
            raise RuntimeError(f"Ultralytics already has a module named {c.__name__}. Rename yours.")
        setattr(tasks, c.__name__, c)
    tasks.BENCH_MODULES, tasks.BENCH_RULES, tasks.bench_rule = frozenset(classes), RULES, rule_for
    branch = "".join(found[0] + line + "\n" for line in BRANCH.splitlines())
    exec(compile(ANCHOR.sub(lambda m: branch + m.group(0), source), tasks.__file__, "exec"), tasks.__dict__)


register()
