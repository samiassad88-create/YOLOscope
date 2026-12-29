"""Neck and attention modules for YOLOscope.

Every module keeps the size and channels of its (first) input, so it can be placed on any feature map.
The channel counts are filled in by register.py, never written by hand.
"""
import importlib
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv


# --- generic attention, for the "does any attention do the job?" control ---
class SEAttn(nn.Module):
    """Squeeze-and-excitation: one weight per channel (Hu et al., 2018)."""

    def __init__(self, c, r=16):
        super().__init__()
        m = max(8, c // r)
        self.fc1, self.fc2 = nn.Conv2d(c, m, 1), nn.Conv2d(m, c, 1)

    def forward(self, x):
        w = self.fc2(F.relu(self.fc1(x.mean((2, 3), keepdim=True))))
        return x * w.sigmoid()


class ECAAttn(nn.Module):
    """Efficient channel attention: channel weights from a short 1D convolution (Wang et al., 2020)."""

    def __init__(self, c):
        super().__init__()
        t = int(abs((math.log2(c) + 1) / 2))
        k = t if t % 2 else t + 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        w = self.conv(x.mean((2, 3)).unsqueeze(1)).squeeze(1)
        return x * w.sigmoid()[..., None, None]


class CBAMAttn(nn.Module):
    """Channel attention, then one spatial map (Woo et al., 2018)."""

    def __init__(self, c, r=16, k=7):
        super().__init__()
        m = max(8, c // r)
        self.fc1, self.fc2 = nn.Conv2d(c, m, 1, bias=False), nn.Conv2d(m, c, 1, bias=False)
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        a = self.fc2(F.relu(self.fc1(x.mean((2, 3), keepdim=True))))
        b = self.fc2(F.relu(self.fc1(x.amax((2, 3), keepdim=True))))
        x = x * (a + b).sigmoid()
        return x * self.spatial(torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)).sigmoid()


class CoordAttn(nn.Module):
    """Coordinate attention: one weight per row and one per column (Hou et al., 2021)."""

    def __init__(self, c, r=32):
        super().__init__()
        m = max(8, c // r)
        self.mix = Conv(c, m, 1, act=nn.Hardswish())
        self.row, self.col = nn.Conv2d(m, c, 1), nn.Conv2d(m, c, 1)

    def forward(self, x):
        h, w = x.shape[2:]
        y = self.mix(torch.cat((x.mean(3, keepdim=True), x.mean(2, keepdim=True).transpose(2, 3)), 2))
        a, b = y.split((h, w), 2)
        return x * self.row(a).sigmoid() * self.col(b.transpose(2, 3)).sigmoid()


# --- a configurable neck module: every part has its own switch, so every part can be ablated ---
class NeckFusion(nn.Module):
    """Refines one feature map with the help of others.

    Args:
        ch: channels of the inputs. The first input is the map being refined, the others give context.
        pattern: "window" (attention inside windows), "channel" (channel weights) or "conv" (no attention).
        window: window size in cells, for the "window" pattern.
        cross: use the other maps as context. Off: the map only looks at itself.
        gate: learned background gate, one value from 0 to 1 per cell.
    """

    def __init__(self, ch, pattern="window", window=8, cross=True, gate=True):
        super().__init__()
        c = ch[0]
        self.pattern, self.window, self.cross = pattern, window, cross and len(ch) > 1
        self.align = nn.ModuleList(Conv(x, c, 1, act=False) for x in ch[1:]) if self.cross else None
        if pattern == "window":
            self.heads = max(1, c // 32)
            if c % self.heads:
                raise ValueError(f"{c} channels cannot be split into {self.heads} heads")
            self.scale = (c // self.heads) ** -0.5
            self.q, self.kv = Conv(c, c, 1, act=False), Conv(c, 2 * c, 1, act=False)
            self.pe = Conv(c, c, 3, g=c, act=False)
        elif pattern == "channel":
            m = max(8, c // 16)
            self.fc1, self.fc2 = nn.Conv2d(c, m, 1), nn.Conv2d(m, c, 1)
        elif pattern == "conv":
            self.mix = Conv(c, c, 3, g=c)
        else:
            raise ValueError(f"unknown pattern {pattern!r}")
        self.proj = Conv(c, c, 1, act=False)
        self.gate = nn.Conv2d(2 * c, 1, 1) if gate else None

    @staticmethod
    def resize(x, size):
        """Bring a map to the target size: copy cells to enlarge, average cells to shrink."""
        if x.shape[2:] == size:
            return x
        if x.shape[2] < size[0]:
            return F.interpolate(x, size=size, mode="nearest")
        return F.avg_pool2d(x, x.shape[2] // size[0])

    def split(self, x, heads):
        """(B, C, H, W) to (B * windows, heads, cells, C / heads)."""
        b, c, h, w = x.shape
        s = self.window
        x = x.view(b, c, h // s, s, w // s, s).permute(0, 2, 4, 3, 5, 1).reshape(-1, s * s, heads, c // heads)
        return x.transpose(1, 2)

    def attend(self, t, ctx):
        b, c, h, w = t.shape
        s = self.window
        q, (k, v) = self.q(t), self.kv(ctx).chunk(2, 1)
        pe = self.pe(v)
        pad = (0, (s - w % s) % s, 0, (s - h % s) % s)
        q, k, v = (F.pad(z, pad) if pad[1] or pad[3] else z for z in (q, k, v))
        hh, ww = q.shape[2:]
        q, k, v = (self.split(z, self.heads) for z in (q, k, v))
        y = (q @ k.transpose(-2, -1) * self.scale).softmax(-1) @ v
        y = y.transpose(1, 2).reshape(b, hh // s, ww // s, s, s, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, hh, ww)
        return y[:, :, :h, :w] + pe

    def forward(self, x):
        t = x[0]
        ctx = t
        if self.cross:
            ctx = sum(self.resize(f(y), t.shape[2:]) for f, y in zip(self.align, x[1:]))
        if self.pattern == "window":
            y = self.attend(t, ctx)
        elif self.pattern == "channel":
            y = ctx * self.fc2(F.relu(self.fc1(ctx.mean((2, 3), keepdim=True)))).sigmoid()
        else:
            y = self.mix(ctx)
        y = self.proj(y)
        if self.gate is not None:
            y = y * self.gate(torch.cat((t, ctx), 1)).sigmoid()
        return t + y


# --- lightweight and graph blocks. They set their own output channels, scaled like the stock blocks. ---
class ShuffleUnit(nn.Sequential):
    """One unit: works on half of the channels, keeps the other half, then mixes both."""

    def forward(self, x):
        a, b = x.chunk(2, 1)
        return torch.stack((a, super().forward(b)), 2).flatten(1, 2)


class ShuffleStage(nn.Module):
    """ShuffleNetV2 units: half of the channels pass untouched, then channels are shuffled (Ma et al., 2018)."""

    scaled = True

    def __init__(self, c1, c2, n=1):
        super().__init__()
        if c2 % 2:
            raise ValueError("ShuffleStage needs an even number of channels")
        h = c2 // 2
        self.fit = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()
        self.m = nn.ModuleList(ShuffleUnit(Conv(h, h, 1), Conv(h, h, 3, g=h, act=False), Conv(h, h, 1)) for _ in range(n))

    def forward(self, x):
        x = self.fit(x)
        for m in self.m:
            x = m(x)
        return x


class GraphUnit(nn.Module):
    """Cells become nodes. Each node is linked to the k nodes with the most similar features, wherever they are."""

    def __init__(self, c, kind, k, pool):
        super().__init__()
        self.kind, self.k, self.pool = kind, k, pool
        self.enter = Conv(c, c, 1)
        if kind == "gcn":
            self.mix = Conv(c, c, 1)
        elif kind == "sage":
            self.mix = Conv(2 * c, c, 1)
        elif kind == "gat":
            self.value, self.score = Conv(c, c, 1, act=False), nn.Conv2d(2 * c, 1, 1)
        else:
            self.q, self.kv = Conv(c, c, 1, act=False), Conv(c, 2 * c, 1, act=False)
        self.leave = Conv(c, c, 1, act=False)

    def forward(self, x):
        size = x.shape[2:]
        y = self.enter(F.avg_pool2d(x, self.pool) if self.pool > 1 else x)
        b, c, h, w = y.shape
        n = h * w
        f = F.normalize(y.flatten(2), dim=1)
        near = (f.transpose(1, 2) @ f).topk(self.k, dim=-1).indices  # a node is always its own nearest neighbour

        def gather(z):  # (B, C, H, W) to (B, C, N, k)
            z = z.flatten(2)
            return z.gather(2, near.reshape(b, 1, n * self.k).expand(b, z.shape[1], n * self.k)).view(b, -1, n, self.k)

        if self.kind == "gcn":
            z = self.mix(gather(y).mean(-1).view(b, c, h, w))
        elif self.kind == "sage":
            z = self.mix(torch.cat((y, gather(y).mean(-1).view(b, c, h, w)), 1))
        elif self.kind == "gat":
            v = self.value(y)
            g = gather(v)
            own = v.flatten(2).unsqueeze(-1).expand_as(g)
            z = (g * F.leaky_relu(self.score(torch.cat((own, g), 1)), 0.2).softmax(-1)).sum(-1).view(b, c, h, w)
        else:
            q = self.q(y).flatten(2).transpose(1, 2).unsqueeze(2)  # (B, N, 1, C)
            key, v = gather(self.kv(y)).chunk(2, 1)
            a = (q @ key.permute(0, 2, 1, 3) * c**-0.5).softmax(-1)  # (B, N, 1, k)
            z = (a @ v.permute(0, 2, 3, 1)).squeeze(2).transpose(1, 2).reshape(b, c, h, w)
        z = self.leave(z)
        return x + (F.interpolate(z, size=size, mode="nearest") if self.pool > 1 else z)


class GraphStage(nn.Module):
    scaled, kind = True, "gcn"

    def __init__(self, c1, c2, n=1, k=9, pool=1):
        super().__init__()
        self.fit = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()
        self.m = nn.Sequential(*(GraphUnit(c2, self.kind, k, pool) for _ in range(n)))

    def forward(self, x):
        return self.m(self.fit(x))


class GCNStage(GraphStage):
    """Graph convolution: the average of the linked nodes (Kipf and Welling, 2017)."""

    kind = "gcn"


class SAGEStage(GraphStage):
    """GraphSAGE: keeps the node itself apart from the average of its neighbours (Hamilton et al., 2017)."""

    kind = "sage"


class GATStage(GraphStage):
    """Graph attention: learns how much each link counts (Velickovic et al., 2018)."""

    kind = "gat"


class GraphFormerStage(GraphStage):
    """Transformer attention, but only between linked nodes."""

    kind = "transformer"


# --- any CNN as the backbone ---
def _children(net):
    """The top-level layers, as Ultralytics unwraps a torchvision model: a leading Sequential is opened."""
    layers = list(net.children())
    if layers and isinstance(layers[0], nn.Sequential):
        layers = [*layers[0].children(), *layers[1:]]
    return layers


class Backbone(nn.Module):
    """A whole CNN from torchvision, timm or your own file. Gives a list of feature maps, one for each tap.

    kind "torchvision": name is a torchvision model, taps are the numbers of its top-level layers. Layers after the
    last tap are dropped. kind "timm": name is a timm model, taps are its feature numbers. kind "file": name is
    "module.Class" of a file next to this one, and taps are positions in the list that Class() returns.
    ImageNet weights are loaded for torchvision and timm, unless the environment has BENCH_PRETRAINED=0.
    """

    def __init__(self, kind, name, *taps):
        super().__init__()
        self.kind, self.taps = kind, [int(t) for t in taps]
        if not self.taps:
            raise ValueError("Backbone needs at least one tap")
        pretrained = os.environ.get("BENCH_PRETRAINED", "1") != "0"
        try:
            if kind == "torchvision":
                import torchvision

                net = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
                self.body = nn.ModuleList(_children(net)[: max(self.taps) + 1])
            elif kind == "timm":
                import timm

                order = sorted(set(self.taps))
                self.body = timm.create_model(name, features_only=True, pretrained=pretrained, out_indices=tuple(order))
                self.taps = [order.index(t) for t in self.taps]
            elif kind == "file":
                module, _, cls = str(name).rpartition(".")
                self.body = getattr(importlib.import_module(module), cls)()
            else:
                raise ValueError(f"unknown backbone kind {kind!r}")
        except (OSError, RuntimeError) as e:
            if pretrained and kind != "file":
                raise RuntimeError(
                    f"The ImageNet weights of {name} could not be loaded ({e}). This machine may have no internet. "
                    "Copy the weight file into ~/.cache/torch/hub/checkpoints/, or train without them: BENCH_PRETRAINED=0"
                ) from e
            raise

    def forward(self, x):
        if self.kind == "torchvision":
            maps = {}
            for i, layer in enumerate(self.body):
                x = layer(x)
                maps[i] = x
            return [maps[t] for t in self.taps]
        y = self.body(x)
        y = list(y.values()) if isinstance(y, dict) else list(y) if isinstance(y, (list, tuple)) else [y]
        return [y[t] for t in self.taps]


class Pick(nn.Module):
    """One map out of the list that a Backbone gives. c is its channel count, written for the YAML parser."""

    def __init__(self, c, k=0):
        super().__init__()
        self.k = int(k)  # not "i": Ultralytics writes the block number into .i

    def forward(self, x):
        return x[self.k]
