/* YOLOscope: graph engine. No DOM and no 3D code.
   Mirrors parse_model() and the module definitions of Ultralytics 8.4.263. */
const Bench = (() => {
const TARGET = '8.4.263', INPUT = 'input', SCHEMA = 'yolo-dissection-bench', SCHEMA_VERSION = 1;

/* ---------- 1. YAML (the subset that model files use) ---------- */
class YamlError extends Error {
  constructor(msg, line) { super(line ? `Line ${line}: ${msg}` : msg); this.line = line; }
}
function yamlScalar(t) {
  t = t.trim();
  if (/^(~|null|Null|NULL|)$/.test(t)) return null;
  if (/^(true|True|TRUE|yes|Yes|YES|on|On|ON)$/.test(t)) return true;
  if (/^(false|False|FALSE|no|No|NO|off|Off|OFF)$/.test(t)) return false;
  if (/^[-+]?(0|[1-9][\d_]*)$/.test(t)) return parseInt(t.replace(/_/g, ''), 10);
  if (/^[-+]?(\d[\d_]*\.\d*|\.\d+)([eE][-+]\d+)?$/.test(t)) return parseFloat(t.replace(/_/g, ''));
  return t;
}
function stripComment(s) {
  let q = null;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) { if (c === q) q = null; }
    else if ((c === '"' || c === "'") && (i === 0 || /[\s\[{,:]/.test(s[i - 1]))) q = c;
    else if (c === '#' && (i === 0 || /\s/.test(s[i - 1]))) return s.slice(0, i);
  }
  return s;
}
function bracketDepth(s) {
  let d = 0, q = null;
  for (const c of s) {
    if (q) { if (c === q) q = null; }
    else if (c === '"' || c === "'") q = c;
    else if (c === '[' || c === '{') d++;
    else if (c === ']' || c === '}') d--;
  }
  return d;
}
function parseFlow(src, line) {
  let p = 0;
  const ws = () => { while (p < src.length && /\s/.test(src[p])) p++; };
  const quoted = () => {
    const q = src[p++]; let out = '';
    while (p < src.length) {
      if (src[p] === q) { if (q === "'" && src[p + 1] === "'") { out += "'"; p += 2; continue; } p++; return out; }
      if (q === '"' && src[p] === '\\') { p++; out += ({ n: '\n', t: '\t' })[src[p]] ?? src[p]; p++; continue; }
      out += src[p++];
    }
    throw new YamlError('a quoted text is not closed', line);
  };
  const value = depth => {
    ws();
    const c = src[p];
    if (c === '[') {
      p++; const out = [];
      for (;;) {
        ws();
        if (p >= src.length) throw new YamlError('a list "[" is not closed', line);
        if (src[p] === ']') { p++; return out; }
        out.push(value(depth + 1)); ws();
        if (src[p] === ',') p++;
        else if (src[p] !== ']') throw new YamlError('expected "," or "]" in a list', line);
      }
    }
    if (c === '{') {
      p++; const out = {};
      for (;;) {
        ws();
        if (p >= src.length) throw new YamlError('a map "{" is not closed', line);
        if (src[p] === '}') { p++; return out; }
        const k = src[p] === '"' || src[p] === "'" ? quoted() : (() => { let s = ''; while (p < src.length && !/[:,}]/.test(src[p])) s += src[p++]; return s.trim(); })();
        ws(); if (src[p] !== ':') throw new YamlError('expected ":" in a map', line);
        p++; out[k] = value(depth + 1); ws();
        if (src[p] === ',') p++;
        else if (src[p] !== '}') throw new YamlError('expected "," or "}" in a map', line);
      }
    }
    if (c === '"' || c === "'") return quoted();
    if (c === '&' || c === '*' || c === '!') throw new YamlError('anchors, aliases and tags are not supported', line);
    let s = '';
    while (p < src.length && !(depth && /[,\]}]/.test(src[p]))) s += src[p++];
    return yamlScalar(s);
  };
  const v = value(0); ws();
  if (p < src.length) throw new YamlError(`unexpected text "${src.slice(p, p + 20)}"`, line);
  return v;
}
function splitKey(s) {
  let q = null, d = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) { if (c === q) q = null; continue; }
    if (c === '"' || c === "'") q = c;
    else if (c === '[' || c === '{') d++;
    else if (c === ']' || c === '}') d--;
    else if (c === ':' && !d && (i + 1 === s.length || /\s/.test(s[i + 1])))
      return [s.slice(0, i).trim().replace(/^(["'])(.*)\1$/, '$2'), s.slice(i + 1).trim()];
  }
  return null;
}
function parseYAML(text) {
  if (typeof text !== 'string' || !text.trim()) throw new YamlError('the file is empty');
  if (text.length > 400000) throw new YamlError('the file is too large for a model file');
  const raw = text.replace(/^\uFEFF/, '').split(/\r?\n/), L = [];
  for (let i = 0; i < raw.length; i++) {
    let s = stripComment(raw[i]).replace(/\s+$/, '');
    if (!s.trim() || /^---\s*$/.test(s)) continue;
    if (/^ *\t/.test(s)) throw new YamlError('tabs cannot be used for indentation', i + 1);
    const line = i + 1, indent = s.match(/^ */)[0].length;
    s = s.slice(indent);
    while (bracketDepth(s) > 0) {
      if (++i >= raw.length) throw new YamlError('a bracket is not closed', line);
      s += ' ' + stripComment(raw[i]).trim();
    }
    L.push({ indent, s, line });
  }
  if (!L.length) throw new YamlError('the file has no content');
  let p = 0;
  const isSeq = s => s === '-' || s.startsWith('- ');
  function node(indent) {
    const l = L[p];
    if (isSeq(l.s)) {
      const out = [];
      while (p < L.length && L[p].indent === indent && isSeq(L[p].s)) {
        const c = L[p], rest = c.s.slice(1), pad = rest.match(/^ */)[0].length, body = rest.slice(pad);
        if (!body) {
          p++;
          out.push(p < L.length && L[p].indent > indent ? node(L[p].indent) : null);
        } else if (isSeq(body) || (splitKey(body) && !/^[\[{]/.test(body))) {
          L[p] = { indent: indent + 1 + pad, s: body, line: c.line };
          out.push(node(indent + 1 + pad));
        } else { p++; out.push(parseFlow(body, c.line)); }
      }
      if (p < L.length && L[p].indent > indent) throw new YamlError('unexpected indentation', L[p].line);
      return out;
    }
    if (/^[\[{]/.test(l.s) || !splitKey(l.s)) { p++; return parseFlow(l.s, l.line); }
    const out = {};
    while (p < L.length && L[p].indent === indent && !isSeq(L[p].s)) {
      const c = L[p], kv = splitKey(c.s);
      if (!kv) throw new YamlError(`expected "key: value" but found "${c.s.slice(0, 40)}"`, c.line);
      if (Object.prototype.hasOwnProperty.call(out, kv[0])) throw new YamlError(`"${kv[0]}" appears twice`, c.line);
      p++;
      if (/^[|>]/.test(kv[1])) throw new YamlError('multi-line text blocks are not supported', c.line);
      if (kv[1]) out[kv[0]] = parseFlow(kv[1], c.line);
      else if (p < L.length && (L[p].indent > indent || (L[p].indent === indent && isSeq(L[p].s)))) out[kv[0]] = node(L[p].indent);
      else out[kv[0]] = null;
    }
    if (p < L.length && L[p].indent > indent) throw new YamlError('unexpected indentation', L[p].line);
    return out;
  }
  const v = node(L[0].indent);
  if (p < L.length) throw new YamlError('unexpected indentation or structure', L[p].line);
  return v;
}

/* ---------- 2. Arithmetic that must match Python ---------- */
const pyRound = x => { const f = Math.floor(x), d = x - f; return d < .5 ? f : d > .5 ? f + 1 : f % 2 ? f + 1 : f; };
const gcd = (a, b) => b ? gcd(b, a % b) : a;
const divisible = x => Math.ceil(x / 8) * 8;
const isInt = Number.isInteger;

/* ---------- 3. Cost counter ----------
   Ultralytics GFLOPs = 2 x MACs / 1e9. Its counter adds 4 operations per batch-norm element
   and includes attention matrix products. `attn` keeps that share so the inspector can show it. */
class Cost {
  constructor() { this.p = 0; this.m = 0; this.fp = 0; this.fm = 0; this.attn = 0; }
  conv(c1, c2, k, s, h, w, o = {}) {
    const g = o.g ?? 1, d = o.d ?? 1, ke = d > 1 ? d * (k - 1) + 1 : k, p = o.p ?? Math.floor(ke / 2);
    if (c1 % g || c2 % g) throw new Error(`groups = ${g} does not divide ${c1} input and ${c2} output channels`);
    const f = n => Math.floor((n + 2 * p - ke) / s) + 1, H = f(h), W = f(w);
    if (!(H > 0 && W > 0)) throw new Error(`the kernel is larger than the ${h} x ${w} map`);
    if (!(c2 > 0)) throw new Error('an internal layer has no channels');
    const weights = c1 / g * c2 * k * k, macs = c2 * H * W * (c1 / g) * k * k, bn = o.bn ?? true, bias = !!o.bias;
    this.p += weights + (bn ? 2 * c2 : 0) + (bias ? c2 : 0);
    this.m += macs + (bn ? 4 * c2 * H * W : 0);
    this.fp += weights + (bn || bias ? c2 : 0);
    this.fm += macs;
    return [H, W];
  }
  extra(p, m) { this.p += p; this.fp += p; this.m += m; this.fm += m; }
  products(n) { this.m += n; this.fm += n; this.attn += n; }
  add(o, k = 1, fk = k) { this.p += o.p * k; this.m += o.m * k; this.fp += o.fp * fk; this.fm += o.fm * fk; this.attn += o.attn * k; }
}
const bottleneck = (C, c, g, e, k, h, w) => { const m = Math.trunc(c * e); C.conv(c, m, k[0], 1, h, w); C.conv(m, c, k[1], 1, h, w, { g }); };
const c3k = (C, c, n, g, h, w) => {
  const m = Math.trunc(c * .5);
  C.conv(c, m, 1, 1, h, w); C.conv(c, m, 1, 1, h, w); C.conv(2 * m, c, 1, 1, h, w);
  for (let i = 0; i < n; i++) bottleneck(C, m, g, 1, [3, 3], h, w);
};
function psaBlock(C, c, h, w) {
  const heads = Math.max(Math.floor(c / 64), 1);
  if (c % heads) throw new Error(`${c} attention channels cannot be split into ${heads} heads. Choose a channel count that gives a multiple of 64 inside the block`);
  const hd = c / heads, kd = Math.trunc(hd * .5), N = h * w;
  C.conv(c, c + 2 * kd * heads, 1, 1, h, w); C.conv(c, c, 1, 1, h, w); C.conv(c, c, 3, 1, h, w, { g: c });
  C.conv(c, 2 * c, 1, 1, h, w); C.conv(2 * c, c, 1, 1, h, w);
  C.products(N * N * heads * (kd + hd));
}
function areaBlock(C, c, mlp, area, h, w) {
  const N = h * w;
  if (N % area) throw new Error(`area = ${area} does not divide the ${h} x ${w} map into equal parts`);
  C.conv(c, 3 * c, 1, 1, h, w); C.conv(c, c, 1, 1, h, w); C.conv(c, c, 7, 1, h, w, { g: c });
  const hid = Math.trunc(c * mlp);
  C.conv(c, hid, 1, 1, h, w); C.conv(hid, c, 1, 1, h, w);
  C.products(2 * area * (N / area) * (N / area) * c);
}

/* ---------- 4. Module library ----------
   kind: base    = the parser adds input channels and scales the output channels
         raw     = the parser passes the arguments through and assumes output = input channels
   run() returns [c, h, w]; rf() returns [added receptive field in units of the current jump, stride] */
const A = (key, label, type, def, tip) => ({ key, label, type, def, tip });
const chan = A('c2', 'Output channels', 'int', 256, 'Unscaled value, as written in the YAML');
const kArg = d => A('k', 'Kernel', 'int', d), sArg = d => A('s', 'Stride', 'int', d), gArg = A('g', 'Groups', 'int', 1);
const act = A('act', 'Activation', 'bool', true), eArg = A('e', 'Expansion', 'float', .5), sc = d => A('shortcut', 'Residual shortcut', 'bool', d);
const ecaKernel = c => { const t = Math.trunc(Math.abs((Math.log2(c) + 1) / 2)); return t % 2 ? t : t + 1; };
function graphUnit(C, kind, c, k, pool, h, w) {
  const H = Math.floor(h / pool), W = Math.floor(w / pool), N = H * W, P = { bn: false, bias: true }; if (!N) throw new Error(`nodes of ${pool} x ${pool} cells do not fit on a ${h} x ${w} map`); if (k > N) throw new Error(`${k} links per cell, but there are only ${N} nodes`);
  C.conv(c, c, 1, 1, H, W); C.products(N * N * c);
  if (kind === 'gcn') C.conv(c, c, 1, 1, H, W); else if (kind === 'sage') C.conv(2 * c, c, 1, 1, H, W); else if (kind === 'gat') { C.conv(c, c, 1, 1, H, W); C.conv(2 * c, 1, 1, 1, N, k, P); } else { C.conv(c, c, 1, 1, H, W); C.conv(c, 2 * c, 1, 1, H, W); C.products(2 * N * k * c); }
  C.conv(c, c, 1, 1, H, W);
}
const PATTERNS = ['window', 'channel', 'conv'];
const M = {
  Conv: { cat: 'conv', kind: 'base', args: [chan, kArg(1), sArg(1), A('p', 'Padding', 'intnull', null, 'Blank = automatic'), gArg, A('d', 'Dilation', 'int', 1), act], about: 'Convolution, batch norm, activation',
    run: (C, a, [c, h, w]) => [a.c2, ...C.conv(c, a.c2, a.k, a.s, h, w, { p: a.p, g: a.g, d: a.d })], rf: a => [(a.k - 1) * a.d, a.s] },
  DWConv: { cat: 'light', kind: 'base', args: [chan, kArg(1), sArg(1), A('d', 'Dilation', 'int', 1), act], about: 'Depthwise convolution. Cheap, but it does not mix channels',
    run: (C, a, [c, h, w]) => [a.c2, ...C.conv(c, a.c2, a.k, a.s, h, w, { g: gcd(c, a.c2), d: a.d })], rf: a => [(a.k - 1) * a.d, a.s] },
  GhostConv: { cat: 'light', kind: 'base', args: [chan, kArg(1), sArg(1), gArg, act], about: 'Half the maps from a convolution, half from a cheap 5 x 5 depthwise step',
    run: (C, a, [c, h, w]) => { const m = a.c2 / 2, [H, W] = C.conv(c, m, a.k, a.s, h, w, { g: a.g }); C.conv(m, m, 5, 1, H, W, { g: m }); return [a.c2, H, W]; }, rf: a => [a.k - 1 + 4 * a.s, a.s] },
  SCDown: { cat: 'light', kind: 'base', args: [chan, kArg(3), sArg(2)], need: 3, about: 'Pointwise then depthwise downsampling, from YOLOv10',
    run: (C, a, [c, h, w]) => { C.conv(c, a.c2, 1, 1, h, w); return [a.c2, ...C.conv(a.c2, a.c2, a.k, a.s, h, w, { g: a.c2 })]; }, rf: a => [a.k - 1, a.s] },
  RepConv: { cat: 'conv', kind: 'raw', args: [A('c1', 'Input channels (scaled)', 'int', 64), A('c2', 'Output channels (scaled)', 'int', 64), kArg(3), sArg(1), A('p', 'Padding', 'int', 1), gArg, A('d', 'Dilation', 'int', 1), act], need: 2,
    about: 'Two training branches that merge into one convolution. The parser does not scale its channels, so they are fixed numbers',
    run: (C, a, [c, h, w]) => {
      if (a.k !== 3 || a.p !== 1) throw new Error('RepConv only accepts kernel 3 with padding 1');
      if (a.c1 !== c) throw new Error(`input channels are written as ${a.c1} but ${c} arrive. RepConv channels do not follow the model scale`);
      if (a.c2 !== c) throw new Error(`the Ultralytics parser assumes ${c} output channels for RepConv, so ${a.c2} would break the next block`);
      const t = new Cost(), s = t.conv(c, a.c2, 3, a.s, h, w, { p: a.d > 1 ? 1 : 1, g: a.g });
      const u = new Cost(); u.conv(c, a.c2, 1, a.s, h, w, { p: 0, g: a.g });
      if (a.d !== 1) throw new Error('RepConv dilation is not used by Ultralytics. Leave it at 1');
      C.add(t); C.p += u.p; C.m += u.m; return [a.c2, ...s];
    }, rf: a => [2, a.s] },
  C2f: { cat: 'csp', kind: 'base', repeat: true, args: [chan, sc(false), gArg, eArg], about: 'YOLOv8 block. Splits, refines through bottlenecks and keeps every step',
    run: (C, a, [c, h, w], n) => { const m = Math.trunc(a.c2 * a.e); C.conv(c, 2 * m, 1, 1, h, w); C.conv((2 + n) * m, a.c2, 1, 1, h, w); for (let i = 0; i < n; i++) bottleneck(C, m, a.g, 1, [3, 3], h, w); return [a.c2, h, w]; }, rf: (a, n) => [4 * n, 1] },
  C3: { cat: 'csp', kind: 'base', repeat: true, args: [chan, sc(true), gArg, eArg], about: 'YOLOv5 block with three convolutions and a bottleneck chain',
    run: (C, a, [c, h, w], n) => { const m = Math.trunc(a.c2 * a.e); C.conv(c, m, 1, 1, h, w); C.conv(c, m, 1, 1, h, w); C.conv(2 * m, a.c2, 1, 1, h, w); for (let i = 0; i < n; i++) bottleneck(C, m, a.g, 1, [1, 3], h, w); return [a.c2, h, w]; }, rf: (a, n) => [2 * n, 1] },
  C3k2: { cat: 'csp', kind: 'base', repeat: true, args: [chan, A('c3k', 'Use C3k inside', 'bool', false), eArg, A('attn', 'Attention inside', 'bool', false), gArg, sc(true)], about: 'YOLO11 and YOLO26 block. Cheaper than C2f at the same width',
    run: (C, a, [c, h, w], n) => {
      const m = Math.trunc(a.c2 * a.e); C.conv(c, 2 * m, 1, 1, h, w); C.conv((2 + n) * m, a.c2, 1, 1, h, w);
      for (let i = 0; i < n; i++) if (a.attn) { bottleneck(C, m, a.g, .5, [3, 3], h, w); psaBlock(C, m, h, w); } else if (a.c3k) c3k(C, m, 2, a.g, h, w); else bottleneck(C, m, a.g, .5, [3, 3], h, w);
      return [a.c2, h, w];
    }, rf: (a, n) => a.attn ? [Infinity, 1] : [(a.c3k ? 8 : 4) * n, 1] },
  A2C2f: { cat: 'attn', kind: 'base', repeat: true, args: [chan, A('a2', 'Area attention', 'bool', true), A('area', 'Areas', 'int', 1, '1 = the whole map'), A('residual', 'Scaled residual', 'bool', false), A('mlp', 'MLP ratio', 'float', 2), eArg, gArg, sc(true)], about: 'YOLO12 area attention block',
    run: (C, a, [c, h, w], n) => {
      const m = Math.trunc(a.c2 * a.e);
      if (m % 32 || !m) throw new Error(`A2C2f needs inner channels in multiples of 32, but gets ${m}`);
      if (a.a2 && a.residual && c !== a.c2) throw new Error(`the residual needs equal channels, but ${c} arrive and ${a.c2} leave`);
      C.conv(c, m, 1, 1, h, w); C.conv((1 + n) * m, a.c2, 1, 1, h, w);
      if (a.a2 && a.residual) { C.p += a.c2; C.fp += a.c2; }
      for (let i = 0; i < n; i++) if (a.a2) { areaBlock(C, m, a.mlp, a.area, h, w); areaBlock(C, m, a.mlp, a.area, h, w); } else c3k(C, m, 2, a.g, h, w);
      return [a.c2, h, w];
    }, rf: (a, n) => a.a2 ? [Infinity, 1] : [8 * n, 1] },
  C2PSA: { cat: 'attn', kind: 'base', repeat: true, args: [chan, eArg], about: 'Global self-attention on half of the channels',
    run: (C, a, [c, h, w], n) => {
      if (c !== a.c2) throw new Error(`C2PSA needs equal input and output channels, but ${c} arrive and ${a.c2} are set`);
      const m = Math.trunc(c * a.e); C.conv(c, 2 * m, 1, 1, h, w); C.conv(2 * m, c, 1, 1, h, w); for (let i = 0; i < n; i++) psaBlock(C, m, h, w); return [c, h, w];
    }, rf: () => [Infinity, 1] },
  SPPF: { cat: 'pool', kind: 'base', args: [chan, A('k', 'Pool size', 'int', 5), A('n', 'Pool steps', 'int', 3), sc(false)], about: 'Repeated max pooling. Widens the view at almost no cost',
    run: (C, a, [c, h, w]) => {
      if (!(a.k % 2)) throw new Error('SPPF needs an odd pool size');
      const m = Math.floor(c / 2); C.conv(c, m, 1, 1, h, w); C.conv(m * (a.n + 1), a.c2, 1, 1, h, w); return [a.c2, h, w];
    }, rf: a => [(a.k - 1) * a.n, 1] },
  'nn.Upsample': { cat: 'route', kind: 'raw', args: [A('size', 'Fixed size', 'none', null), A('scale', 'Scale factor', 'int', 2), A('mode', 'Mode', 'mode', 'nearest')], need: 2, about: 'Enlarges the map. Adds no new detail',
    run: (C, a, [c, h, w]) => {
      if (a.size !== null) throw new Error('a fixed upsample size is not supported here. Use a scale factor');
      const H = Math.floor(h * a.scale), W = Math.floor(w * a.scale), f = a.mode === 'bilinear' ? 11 : a.mode === 'bicubic' ? 259 : 0;
      C.m += f * c * H * W; C.fm += f * c * H * W; return [c, H, W];
    }, rf: a => [0, 1 / a.scale] },
  'nn.MaxPool2d': { cat: 'route', kind: 'raw', args: [kArg(2), A('s', 'Stride', 'int', 2), A('p', 'Padding', 'int', 0)], need: 1, about: 'Keeps the strongest response in each window',
    run: (C, a, [c, h, w]) => {
      if (a.p > a.k / 2) throw new Error('pool padding can be at most half of the kernel');
      const f = n => Math.floor((n + 2 * a.p - a.k) / a.s) + 1; if (f(h) < 1) throw new Error('the pool is larger than the map'); return [c, f(h), f(w)];
    }, rf: a => [a.k - 1, a.s] },
  /* Modules that Ultralytics does not have. Their PyTorch code is in bench_modules.py, exported with the model.
     kind keep = one input, same size and channels out. */
  SEAttn: { cat: 'attn', kind: 'keep', bench: true, args: [], need: 0, about: 'Generic control: one learned weight per channel',
    run: (C, a, [c, h, w]) => { const m = Math.max(8, Math.floor(c / 16)); C.extra(2 * c * m + m + c, 2 * c * m); return [c, h, w]; }, rf: () => [Infinity, 1] },
  ECAAttn: { cat: 'attn', kind: 'keep', bench: true, args: [], need: 0, about: 'Generic control: channel weights from a tiny 1D convolution',
    run: (C, a, [c, h, w]) => { const k = ecaKernel(c); C.extra(k, c * k); return [c, h, w]; }, rf: () => [Infinity, 1] },
  CBAMAttn: { cat: 'attn', kind: 'keep', bench: true, args: [], need: 0, about: 'Generic control: channel weights, then one spatial map',
    run: (C, a, [c, h, w]) => { const m = Math.max(8, Math.floor(c / 16)); C.extra(2 * c * m, 4 * c * m); C.extra(98, 98 * h * w); return [c, h, w]; }, rf: () => [Infinity, 1] },
  CoordAttn: { cat: 'attn', kind: 'keep', bench: true, args: [], need: 0, about: 'Generic control: one weight per row and one per column',
    run: (C, a, [c, h, w]) => { const m = Math.max(8, Math.floor(c / 32)); C.conv(c, m, 1, 1, h + w, 1); C.conv(m, c, 1, 1, h, 1, { bn: false, bias: true }); C.conv(m, c, 1, 1, w, 1, { bn: false, bias: true }); return [c, h, w]; }, rf: () => [Infinity, 1] },
  NeckFusion: { cat: 'mine', kind: 'multi', bench: true, need: 0, args: [A('pattern', 'Pattern', 'pattern', 'window'), A('window', 'Window', 'int', 8, 'Cells per side'), A('cross', 'Cross-scale path', 'bool', true, 'Uses the other maps as context'), A('gate', 'Background gate', 'bool', true, 'One learned value per cell')], about: 'Refines its first input with help from the others. Each part can be switched off',
    fuse: (C, a, inp) => {
      const [c, h, w] = inp[0], P = { bn: false, bias: true };
      if (a.cross) inp.slice(1).forEach(([ci, hi, wi], k) => { const up = hi < h, t = up ? h / hi : hi / h; if (!isInt(t) || (up ? wi * t !== w : wi !== w * t)) throw new Error(`input ${k + 2} is ${hi} x ${wi}, which is not a whole multiple of the ${h} x ${w} target`); C.conv(ci, c, 1, 1, hi, wi); });
      if (a.pattern === 'window') { const H = Math.max(1, Math.floor(c / 32)); if (c % H) throw new Error(`${c} channels cannot be split into ${H} heads. Use a multiple of 32 channels`); C.conv(c, c, 1, 1, h, w); C.conv(c, 2 * c, 1, 1, h, w); C.conv(c, c, 3, 1, h, w, { g: c }); C.products(2 * Math.ceil(h / a.window) * Math.ceil(w / a.window) * a.window ** 4 * c); }
      else if (a.pattern === 'channel') { const m = Math.max(8, Math.floor(c / 16)); C.conv(c, m, 1, 1, 1, 1, P); C.conv(m, c, 1, 1, 1, 1, P); }
      else C.conv(c, c, 3, 1, h, w, { g: c });
      C.conv(c, c, 1, 1, h, w); if (a.gate) C.conv(2 * c, 1, 1, 1, h, w, P); return [c, h, w];
    } },
  /* Lightweight and graph blocks. Output channels are scaled like the stock blocks, repeats go inside. */
  ShuffleStage: { cat: 'light', kind: 'base', repeat: true, bench: true, args: [chan], about: 'ShuffleNetV2 units: half of the channels pass untouched, so it is very cheap',
    run: (C, a, [c, h, w], n) => { if (c !== a.c2) C.conv(c, a.c2, 1, 1, h, w); const m = a.c2 / 2; for (let i = 0; i < n; i++) { C.conv(m, m, 1, 1, h, w); C.conv(m, m, 3, 1, h, w, { g: m }); C.conv(m, m, 1, 1, h, w); } return [a.c2, h, w]; }, rf: (a, n) => [2 * n, 1] },
  ...Object.fromEntries([['GCNStage', 'gcn', 'Graph convolution: averages the linked cells'], ['SAGEStage', 'sage', 'GraphSAGE: keeps each cell apart from the average of its links'], ['GATStage', 'gat', 'Graph attention: learns how much each link counts'], ['GraphFormerStage', 'transformer', 'Transformer attention, only between linked cells']].map(([name, kind, about]) => [name, { cat: 'graph', kind: 'base', repeat: true, bench: true, graph: kind, args: [chan, A('k', 'Links per cell', 'int', 9), A('pool', 'Cells per node, per side', 'int', 1, '2 joins 2 × 2 cells into one node and cuts the pairs by 16')], about: about + '. Links go to the most similar cells, however far away',
    run: (C, a, [c, h, w], n) => { if (c !== a.c2) C.conv(c, a.c2, 1, 1, h, w); for (let i = 0; i < n; i++) graphUnit(C, kind, a.c2, a.k, a.pool, h, w); return [a.c2, h, w]; }, rf: () => [Infinity, 1] }])),
  /* A whole outside CNN. Its numbers are measured in PyTorch by probe_backbone.py and kept in BACKBONES. */
  Backbone: { cat: 'cnn', kind: 'keep', bench: true, hidden: true, free: true, args: [], need: 0, about: 'A whole CNN from torchvision, timm or your own file. It gives several maps, and each Pick block takes one', rf: () => [NaN, 1] },
  Pick: { cat: 'cnn', kind: 'keep', bench: true, hidden: true, free: true, args: [], need: 0, about: 'One map of the Backbone block before it', rf: () => [NaN, 1] },
  Concat: { cat: 'route', kind: 'multi', args: [A('dim', 'Dimension', 'one', 1)], need: 0, about: 'Joins maps of equal size along the channels' },
  Detect: { cat: 'detect', kind: 'multi', args: [A('nc', 'Classes', 'nc', 'nc')], need: 1, about: 'Predicts boxes and classes at every connected scale' }
};
const CATS = { conv: ['Conv', '#3b82f6'], csp: ['C2f family', '#8b5cf6'], light: ['Lightweight', '#06b6d4'], pool: ['SPPF', '#14b8a6'], route: ['Routing', '#f59e0b'], cnn: ['Outside backbone', '#0d9488'], attn: ['Attention', '#f43f5e'], mine: ['Your module', '#f0abfc'], graph: ['Graph', '#d946ef'], ultra: ['Measured in Ultralytics', '#64748b'], detect: ['Heads', '#10b981'] };

/* Your own module: PyTorch code, what the class receives, what comes out, and cost formulas. YOLOscope cannot run the
   code, so all of this is your statement until verify.py compares it with the real module. */
const OUT_SIZES = ['same', 'half', 'double', 'list'], RECEIVES = ['auto', 'maps', 'first', 'io', 'none'];
const FORMULA_VARS = ['c', 'h', 'w', 's', 'c1', 'c2', 'c3', 'c4', 'h1', 'h2', 'h3', 'h4', 'w1', 'w2', 'w3', 'w4', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6'];
function formula(text, known = FORMULA_VARS) {
  const t = String(text).match(/\d+\.?\d*|[a-z]+\d*|[-+*/^(),]|\S/gi) || []; let p = 0; const eat = x => t[p] === x ? ++p : 0, fail = m => { throw new Error(`Formula: ${m}`); };
  const atom = () => {
    const k = t[p]; if (k === undefined) fail('something is missing at the end');
    if (eat('(')) { const v = sum(); if (!eat(')')) fail('a bracket is not closed'); return v; } if (eat('-')) { const v = power(); return e => -v(e); }
    p++; if (/^\d/.test(k)) return () => +k;
    if (['min', 'max', 'floor', 'ceil'].includes(k)) { if (!eat('(')) fail(`${k} needs brackets`); const l = [sum()]; while (eat(',')) l.push(sum()); if (!eat(')')) fail('a bracket is not closed'); return e => Math[k](...l.map(f => f(e))); }
    if (FORMULA_VARS.includes(k) && !known.includes(k)) fail(`${k} cannot be used for the output channels. Use c, c2, s and a1, a2`); if (FORMULA_VARS.includes(k)) return e => { if (e[k] === undefined) throw new Error(`the formula uses ${k}, which this block does not have`); return e[k]; };
    return fail(`"${k}" is not known. Use c, h, w for the first input, c2, h2, w2 for the second, and a1, a2 for your arguments`);
  };
  const power = () => { const a = atom(); if (eat('^')) { const b = power(); return e => a(e) ** b(e); } return a; };
  const product = () => { let a = power(); for (;;) { const l = a; if (eat('*')) { const b = power(); a = e => l(e) * b(e); } else if (eat('/')) { const b = power(); a = e => l(e) / b(e); } else return a; } };
  const sum = () => { let a = product(); for (;;) { const l = a; if (eat('+')) { const b = product(); a = e => l(e) + b(e); } else if (eat('-')) { const b = product(); a = e => l(e) - b(e); } else return a; } };
  const f = sum(); if (p < t.length) fail(`"${t[p]}" was not expected`); return f;
}
function defineModule(name, spec) {
  if (!/^[A-Z][A-Za-z0-9]{2,39}$/.test(name)) throw new Error('The module name must start with a capital and use only letters and digits, such as MyNeck');
  if (M[name] && !M[name].own) throw new Error(`${name} already exists. Choose another name`);
  if (!new RegExp(`^class\\s+${name}\\s*\\(`, 'm').test(spec.code || '')) throw new Error(`The code must contain "class ${name}(nn.Module):"`);
  const cost = k => { const t = String(spec[k] || '').trim(); return t ? formula(t) : null; }, params = cost('params'), macs = cost('macs');
  const outText = String(spec.out || '').trim(), outC = outText ? formula(outText, FORMULA_VARS.filter(v => !/^[hw]/.test(v))) : null, size = spec.size || 'same', gets = spec.gets || 'auto';
  if (!OUT_SIZES.includes(size)) throw new Error('the output size is not known'); if (!RECEIVES.includes(gets)) throw new Error('what the class receives is not known'); if (size === 'list' && !outC) throw new Error('write how many numbers come out');
  const work = (C, args, inp) => { const e = { c: inp[0][0], h: inp[0][1], w: inp[0][2], s: inp.length }; inp.forEach(([c, h, w], i) => Object.assign(e, { ['c' + (i + 1)]: c, ['h' + (i + 1)]: h, ['w' + (i + 1)]: w })); args.forEach((v, i) => { e['a' + (i + 1)] = Number(v); }); const n = f => { const v = f(e); if (!Number.isFinite(v) || v < 0) throw new Error('a cost formula gives no valid number here'); return v; }; if (params) C.extra(Math.round(n(params)), 0); if (macs) C.extra(0, n(macs));
    let [c, h, w] = inp[0]; if (outC) { c = outC(e); if (!isInt(c) || c < 1) throw new Error(`the output formula gives ${c}, which is not a whole number above 0`); }
    if (size === 'list') return [c, 1, 1]; if (size === 'half') { h = Math.ceil(h / 2); w = Math.ceil(w / 2); } if (size === 'double') { h *= 2; w *= 2; } return [c, h, w]; };
  M[name] = { cat: 'mine', kind: spec.multi ? 'multi' : 'keep', bench: true, own: { name, multi: !!spec.multi, code: spec.code, params: spec.params || '', macs: spec.macs || '', out: outText, size, gets, eq: String(spec.eq || '').slice(0, 4000) }, free: true, args: [], need: 0, unknown: !params || !macs, about: 'Your own module. Its costs come from your formulas', fuse: spec.multi ? work : undefined, run: (C, a, shape) => work(C, a.list, [shape]), rf: () => [NaN, { half: 2, double: .5 }[size] || 1] };
}
/* ---------- Outside backbones ----------
   Any CNN can take the place of the YOLO backbone. YOLOscope cannot run PyTorch, so probe_backbone.py measures the
   network once and writes backbone.json: every output it can give, with channels, stride, parameters and cost.
   Parameters and cost are those of the network up to that output. Five common networks are measured in advance. */
const BACKBONES = {}, BACKBONE_KINDS = { torchvision: 'torchvision', timm: 'timm', file: 'your own file' };
const backboneKey = (kind, name) => `${kind}/${name}`;
const PY_WORDS = ['True', 'False', 'None', 'nc', 'ch', 'act', 'scales', 'scale', 'depth', 'width', 'max_channels', 'legacy', 'args', 'layers', 'save', 'verbose', 'torch', 'nn', 'ast', 'inf', 'nan'];
function parseGraph(list) {
  const seen = new Set(['in']), KINDS = ['conv', 'bn', 'ln', 'linear', 'act', 'maxpool', 'avgpool', 'mean', 'add', 'mul', 'cat', 'weight', 'other'];
  const graph = list.map((x, k) => { const [id, kind, from, out, params, layer, o = {}] = x, bad = () => { throw new Error(`Step ${k} of the traced network is wrong`); };
      if (typeof id !== 'string' || seen.has(id) || !KINDS.includes(kind) || !Array.isArray(from) || from.some(f => !seen.has(f)) || !(out === null || kind === 'weight' || (Array.isArray(out) && out.length === 3 && out.every(v => isInt(v) && v > 0))) || !isInt(params) || params < 0 || typeof layer !== 'string' || !o || typeof o !== 'object') bad();
      for (const q of ['c1', 'c2', 'k', 's', 'p', 'g', 'd']) if (q in o && !(isInt(o[q]) && o[q] >= 0)) bad(); seen.add(id);
      return { id, kind, from, out: kind === 'weight' ? [params, 1, 1] : out, params, layer: layer.slice(0, 120), c1: o.c1, c2: o.c2, k: o.k, s: o.s, p: o.p, g: o.g, d: o.d, bias: !!o.bias, act: typeof o.act === 'string' ? o.act.slice(0, 20) : '', name: typeof o.name === 'string' ? o.name.slice(0, 40) : '' }; });
  return { graph, seen };
}
function defineBackbone(d) {
  if (typeof d === 'string') { try { d = JSON.parse(d); } catch { throw new Error('This is not a backbone.json file: it is not valid JSON'); } }
  if (!d || typeof d !== 'object' || (d.schema !== 'bench-backbone' && !d.preset)) throw new Error('This is not a backbone.json file. Make one with probe_backbone.py');
  if (d.version > 1) throw new Error('This backbone.json was written by a newer probe_backbone.py. Use the script from this bench');
  const { kind, name } = d, word = /^[A-Za-z_][A-Za-z0-9_]*$/;
  if (!BACKBONE_KINDS[kind]) throw new Error('The kind of backbone must be torchvision, timm or file');
  if (typeof name !== 'string' || name.length > 80 || !name.split('.').every(p => word.test(p)) || PY_WORDS.includes(name)) throw new Error('The name of the backbone must be made of letters, digits, _ and dots');
  if (kind === 'file' && (name.split('.').length !== 2 || typeof d.code !== 'string' || !d.code.trim() || d.code.length > 400000 || d.code.includes('</script'))) throw new Error('A backbone from your own file needs "module.Class" as its name, and the code of the file');
  if (!Array.isArray(d.outputs) || !d.outputs.length || d.outputs.length > 200) throw new Error('The file lists no outputs');
  const outputs = d.outputs.map(o => Array.isArray(o) ? { tap: o[0], layer: o[1], c: o[2], stride: o[3], params: o[4], macs: o[5], end: o[6] } : o).map(o => {
    if (!o || !isInt(o.tap) || o.tap < 0 || !isInt(o.c) || o.c < 1 || !(o.stride > 0) || !isInt(o.params) || o.params < 0 || !(o.macs === null || o.macs === undefined || (Number.isFinite(o.macs) && o.macs >= 0))) throw new Error('An output in the file has wrong numbers');
    return { tap: o.tap, layer: String(o.layer ?? '').slice(0, 60), c: o.c, stride: o.stride, params: o.params, macs: o.macs ?? null, end: typeof o.end === 'string' ? o.end : null }; });
  if (new Set(outputs.map(o => o.tap)).size !== outputs.length) throw new Error('Two outputs in the file have the same number');
  if (!isInt(d.input) || d.input < 32) throw new Error('The file does not say at which image size it was measured');
  let graph = null;
  if (Array.isArray(d.graph) && d.graph.length) {
    if (d.graph.length > 6000) throw new Error('The traced network is too large: more than 6000 steps');
    const { graph: gr, seen } = parseGraph(d.graph); graph = gr;
    if (outputs.some(o => o.end && !seen.has(o.end))) throw new Error('An output of the file ends at a step that the traced network does not have');
    if (outputs.some(o => !o.end)) graph = null;
  }
  const b = { kind, name, label: String(d.label || name).slice(0, 60), input: d.input, library: String(d.library || '').slice(0, 60), outputs, preset: !!d.preset, ...(kind === 'file' ? { code: d.code } : {}), ...(graph ? { graph } : {}) };
  BACKBONES[backboneKey(kind, name)] = b; return b;
}
[
  { kind: 'torchvision', name: 'resnet18', label: 'ResNet-18', input: 640, preset: true, outputs: [[0, 'conv1', 64, 2, 9408, 963379200, 't0'], [1, 'bn1', 64, 2, 9536, 989593600, 't1'], [2, 'relu', 64, 2, 9536, 989593600, 't2'], [3, 'maxpool', 64, 4, 9536, 989593600, 't3'], [4, 'layer1', 64, 4, 157504, 4790681600, 't17'], [5, 'layer2', 128, 8, 683072, 8162508800, 't33'], [6, 'layer3', 256, 16, 2782784, 11526144000, 't49'], [7, 'layer4', 512, 32, 11176512, 14885683200, 't65']], graph: [["t0","conv",["in"],[64,320,320],9408,"conv1",{"c1":3,"c2":64,"k":7,"s":2,"p":3,"g":1,"d":1,"bias":false}],["t1","bn",["t0"],[64,320,320],128,"bn1",{}],["t2","act",["t1"],[64,320,320],0,"relu",{"act":"ReLU"}],["t3","maxpool",["t2"],[64,160,160],0,"maxpool",{"k":3,"s":2,"p":1}],["t4","conv",["t3"],[64,160,160],36864,"layer1.0.conv1",{"c1":64,"c2":64,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t5","bn",["t4"],[64,160,160],128,"layer1.0.bn1",{}],["t6","act",["t5"],[64,160,160],0,"layer1.0.relu",{"act":"ReLU"}],["t7","conv",["t6"],[64,160,160],36864,"layer1.0.conv2",{"c1":64,"c2":64,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t8","bn",["t7"],[64,160,160],128,"layer1.0.bn2",{}],["t9","add",["t8","t3"],[64,160,160],0,"",{"name":"add"}],["t10","act",["t9"],[64,160,160],0,"layer1.0.relu",{"act":"ReLU"}],["t11","conv",["t10"],[64,160,160],36864,"layer1.1.conv1",{"c1":64,"c2":64,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t12","bn",["t11"],[64,160,160],128,"layer1.1.bn1",{}],["t13","act",["t12"],[64,160,160],0,"layer1.1.relu",{"act":"ReLU"}],["t14","conv",["t13"],[64,160,160],36864,"layer1.1.conv2",{"c1":64,"c2":64,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t15","bn",["t14"],[64,160,160],128,"layer1.1.bn2",{}],["t16","add",["t15","t10"],[64,160,160],0,"",{"name":"add"}],["t17","act",["t16"],[64,160,160],0,"layer1.1.relu",{"act":"ReLU"}],["t18","conv",["t17"],[128,80,80],73728,"layer2.0.conv1",{"c1":64,"c2":128,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t19","bn",["t18"],[128,80,80],256,"layer2.0.bn1",{}],["t20","act",["t19"],[128,80,80],0,"layer2.0.relu",{"act":"ReLU"}],["t21","conv",["t20"],[128,80,80],147456,"layer2.0.conv2",{"c1":128,"c2":128,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t22","bn",["t21"],[128,80,80],256,"layer2.0.bn2",{}],["t23","conv",["t17"],[128,80,80],8192,"layer2.0.downsample.0",{"c1":64,"c2":128,"k":1,"s":2,"p":0,"g":1,"d":1,"bias":false}],["t24","bn",["t23"],[128,80,80],256,"layer2.0.downsample.1",{}],["t25","add",["t22","t24"],[128,80,80],0,"",{"name":"add"}],["t26","act",["t25"],[128,80,80],0,"layer2.0.relu",{"act":"ReLU"}],["t27","conv",["t26"],[128,80,80],147456,"layer2.1.conv1",{"c1":128,"c2":128,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t28","bn",["t27"],[128,80,80],256,"layer2.1.bn1",{}],["t29","act",["t28"],[128,80,80],0,"layer2.1.relu",{"act":"ReLU"}],["t30","conv",["t29"],[128,80,80],147456,"layer2.1.conv2",{"c1":128,"c2":128,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t31","bn",["t30"],[128,80,80],256,"layer2.1.bn2",{}],["t32","add",["t31","t26"],[128,80,80],0,"",{"name":"add"}],["t33","act",["t32"],[128,80,80],0,"layer2.1.relu",{"act":"ReLU"}],["t34","conv",["t33"],[256,40,40],294912,"layer3.0.conv1",{"c1":128,"c2":256,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t35","bn",["t34"],[256,40,40],512,"layer3.0.bn1",{}],["t36","act",["t35"],[256,40,40],0,"layer3.0.relu",{"act":"ReLU"}],["t37","conv",["t36"],[256,40,40],589824,"layer3.0.conv2",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t38","bn",["t37"],[256,40,40],512,"layer3.0.bn2",{}],["t39","conv",["t33"],[256,40,40],32768,"layer3.0.downsample.0",{"c1":128,"c2":256,"k":1,"s":2,"p":0,"g":1,"d":1,"bias":false}],["t40","bn",["t39"],[256,40,40],512,"layer3.0.downsample.1",{}],["t41","add",["t38","t40"],[256,40,40],0,"",{"name":"add"}],["t42","act",["t41"],[256,40,40],0,"layer3.0.relu",{"act":"ReLU"}],["t43","conv",["t42"],[256,40,40],589824,"layer3.1.conv1",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t44","bn",["t43"],[256,40,40],512,"layer3.1.bn1",{}],["t45","act",["t44"],[256,40,40],0,"layer3.1.relu",{"act":"ReLU"}],["t46","conv",["t45"],[256,40,40],589824,"layer3.1.conv2",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t47","bn",["t46"],[256,40,40],512,"layer3.1.bn2",{}],["t48","add",["t47","t42"],[256,40,40],0,"",{"name":"add"}],["t49","act",["t48"],[256,40,40],0,"layer3.1.relu",{"act":"ReLU"}],["t50","conv",["t49"],[512,20,20],1179648,"layer4.0.conv1",{"c1":256,"c2":512,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t51","bn",["t50"],[512,20,20],1024,"layer4.0.bn1",{}],["t52","act",["t51"],[512,20,20],0,"layer4.0.relu",{"act":"ReLU"}],["t53","conv",["t52"],[512,20,20],2359296,"layer4.0.conv2",{"c1":512,"c2":512,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t54","bn",["t53"],[512,20,20],1024,"layer4.0.bn2",{}],["t55","conv",["t49"],[512,20,20],131072,"layer4.0.downsample.0",{"c1":256,"c2":512,"k":1,"s":2,"p":0,"g":1,"d":1,"bias":false}],["t56","bn",["t55"],[512,20,20],1024,"layer4.0.downsample.1",{}],["t57","add",["t54","t56"],[512,20,20],0,"",{"name":"add"}],["t58","act",["t57"],[512,20,20],0,"layer4.0.relu",{"act":"ReLU"}],["t59","conv",["t58"],[512,20,20],2359296,"layer4.1.conv1",{"c1":512,"c2":512,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t60","bn",["t59"],[512,20,20],1024,"layer4.1.bn1",{}],["t61","act",["t60"],[512,20,20],0,"layer4.1.relu",{"act":"ReLU"}],["t62","conv",["t61"],[512,20,20],2359296,"layer4.1.conv2",{"c1":512,"c2":512,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t63","bn",["t62"],[512,20,20],1024,"layer4.1.bn2",{}],["t64","add",["t63","t58"],[512,20,20],0,"",{"name":"add"}],["t65","act",["t64"],[512,20,20],0,"layer4.1.relu",{"act":"ReLU"}]] },
  { kind: 'torchvision', name: 'resnet50', label: 'ResNet-50', input: 640, preset: true, outputs: [[0, 'conv1', 64, 2, 9408, 963379200, 't0'], [1, 'bn1', 64, 2, 9536, 989593600, 't1'], [2, 'relu', 64, 2, 9536, 989593600, 't2'], [3, 'maxpool', 64, 4, 9536, 989593600, 't3'], [4, 'layer1', 256, 4, 225344, 6586368000, 't35'], [5, 'layer2', 512, 8, 1444928, 15076556800, 't77'], [6, 'layer3', 1024, 16, 8543296, 27100774400, 't139'], [7, 'layer4', 2048, 32, 23508032, 33727283200, 't171']], graph: [["t0","conv",["in"],[64,320,320],9408,"conv1",{"c1":3,"c2":64,"k":7,"s":2,"p":3,"g":1,"d":1,"bias":false}],["t1","bn",["t0"],[64,320,320],128,"bn1",{}],["t2","act",["t1"],[64,320,320],0,"relu",{"act":"ReLU"}],["t3","maxpool",["t2"],[64,160,160],0,"maxpool",{"k":3,"s":2,"p":1}],["t4","conv",["t3"],[64,160,160],4096,"layer1.0.conv1",{"c1":64,"c2":64,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t5","bn",["t4"],[64,160,160],128,"layer1.0.bn1",{}],["t6","act",["t5"],[64,160,160],0,"layer1.0.relu",{"act":"ReLU"}],["t7","conv",["t6"],[64,160,160],36864,"layer1.0.conv2",{"c1":64,"c2":64,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t8","bn",["t7"],[64,160,160],128,"layer1.0.bn2",{}],["t9","act",["t8"],[64,160,160],0,"layer1.0.relu",{"act":"ReLU"}],["t10","conv",["t9"],[256,160,160],16384,"layer1.0.conv3",{"c1":64,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t11","bn",["t10"],[256,160,160],512,"layer1.0.bn3",{}],["t12","conv",["t3"],[256,160,160],16384,"layer1.0.downsample.0",{"c1":64,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t13","bn",["t12"],[256,160,160],512,"layer1.0.downsample.1",{}],["t14","add",["t11","t13"],[256,160,160],0,"",{"name":"add"}],["t15","act",["t14"],[256,160,160],0,"layer1.0.relu",{"act":"ReLU"}],["t16","conv",["t15"],[64,160,160],16384,"layer1.1.conv1",{"c1":256,"c2":64,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t17","bn",["t16"],[64,160,160],128,"layer1.1.bn1",{}],["t18","act",["t17"],[64,160,160],0,"layer1.1.relu",{"act":"ReLU"}],["t19","conv",["t18"],[64,160,160],36864,"layer1.1.conv2",{"c1":64,"c2":64,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t20","bn",["t19"],[64,160,160],128,"layer1.1.bn2",{}],["t21","act",["t20"],[64,160,160],0,"layer1.1.relu",{"act":"ReLU"}],["t22","conv",["t21"],[256,160,160],16384,"layer1.1.conv3",{"c1":64,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t23","bn",["t22"],[256,160,160],512,"layer1.1.bn3",{}],["t24","add",["t23","t15"],[256,160,160],0,"",{"name":"add"}],["t25","act",["t24"],[256,160,160],0,"layer1.1.relu",{"act":"ReLU"}],["t26","conv",["t25"],[64,160,160],16384,"layer1.2.conv1",{"c1":256,"c2":64,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t27","bn",["t26"],[64,160,160],128,"layer1.2.bn1",{}],["t28","act",["t27"],[64,160,160],0,"layer1.2.relu",{"act":"ReLU"}],["t29","conv",["t28"],[64,160,160],36864,"layer1.2.conv2",{"c1":64,"c2":64,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t30","bn",["t29"],[64,160,160],128,"layer1.2.bn2",{}],["t31","act",["t30"],[64,160,160],0,"layer1.2.relu",{"act":"ReLU"}],["t32","conv",["t31"],[256,160,160],16384,"layer1.2.conv3",{"c1":64,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t33","bn",["t32"],[256,160,160],512,"layer1.2.bn3",{}],["t34","add",["t33","t25"],[256,160,160],0,"",{"name":"add"}],["t35","act",["t34"],[256,160,160],0,"layer1.2.relu",{"act":"ReLU"}],["t36","conv",["t35"],[128,160,160],32768,"layer2.0.conv1",{"c1":256,"c2":128,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t37","bn",["t36"],[128,160,160],256,"layer2.0.bn1",{}],["t38","act",["t37"],[128,160,160],0,"layer2.0.relu",{"act":"ReLU"}],["t39","conv",["t38"],[128,80,80],147456,"layer2.0.conv2",{"c1":128,"c2":128,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t40","bn",["t39"],[128,80,80],256,"layer2.0.bn2",{}],["t41","act",["t40"],[128,80,80],0,"layer2.0.relu",{"act":"ReLU"}],["t42","conv",["t41"],[512,80,80],65536,"layer2.0.conv3",{"c1":128,"c2":512,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t43","bn",["t42"],[512,80,80],1024,"layer2.0.bn3",{}],["t44","conv",["t35"],[512,80,80],131072,"layer2.0.downsample.0",{"c1":256,"c2":512,"k":1,"s":2,"p":0,"g":1,"d":1,"bias":false}],["t45","bn",["t44"],[512,80,80],1024,"layer2.0.downsample.1",{}],["t46","add",["t43","t45"],[512,80,80],0,"",{"name":"add"}],["t47","act",["t46"],[512,80,80],0,"layer2.0.relu",{"act":"ReLU"}],["t48","conv",["t47"],[128,80,80],65536,"layer2.1.conv1",{"c1":512,"c2":128,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t49","bn",["t48"],[128,80,80],256,"layer2.1.bn1",{}],["t50","act",["t49"],[128,80,80],0,"layer2.1.relu",{"act":"ReLU"}],["t51","conv",["t50"],[128,80,80],147456,"layer2.1.conv2",{"c1":128,"c2":128,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t52","bn",["t51"],[128,80,80],256,"layer2.1.bn2",{}],["t53","act",["t52"],[128,80,80],0,"layer2.1.relu",{"act":"ReLU"}],["t54","conv",["t53"],[512,80,80],65536,"layer2.1.conv3",{"c1":128,"c2":512,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t55","bn",["t54"],[512,80,80],1024,"layer2.1.bn3",{}],["t56","add",["t55","t47"],[512,80,80],0,"",{"name":"add"}],["t57","act",["t56"],[512,80,80],0,"layer2.1.relu",{"act":"ReLU"}],["t58","conv",["t57"],[128,80,80],65536,"layer2.2.conv1",{"c1":512,"c2":128,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t59","bn",["t58"],[128,80,80],256,"layer2.2.bn1",{}],["t60","act",["t59"],[128,80,80],0,"layer2.2.relu",{"act":"ReLU"}],["t61","conv",["t60"],[128,80,80],147456,"layer2.2.conv2",{"c1":128,"c2":128,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t62","bn",["t61"],[128,80,80],256,"layer2.2.bn2",{}],["t63","act",["t62"],[128,80,80],0,"layer2.2.relu",{"act":"ReLU"}],["t64","conv",["t63"],[512,80,80],65536,"layer2.2.conv3",{"c1":128,"c2":512,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t65","bn",["t64"],[512,80,80],1024,"layer2.2.bn3",{}],["t66","add",["t65","t57"],[512,80,80],0,"",{"name":"add"}],["t67","act",["t66"],[512,80,80],0,"layer2.2.relu",{"act":"ReLU"}],["t68","conv",["t67"],[128,80,80],65536,"layer2.3.conv1",{"c1":512,"c2":128,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t69","bn",["t68"],[128,80,80],256,"layer2.3.bn1",{}],["t70","act",["t69"],[128,80,80],0,"layer2.3.relu",{"act":"ReLU"}],["t71","conv",["t70"],[128,80,80],147456,"layer2.3.conv2",{"c1":128,"c2":128,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t72","bn",["t71"],[128,80,80],256,"layer2.3.bn2",{}],["t73","act",["t72"],[128,80,80],0,"layer2.3.relu",{"act":"ReLU"}],["t74","conv",["t73"],[512,80,80],65536,"layer2.3.conv3",{"c1":128,"c2":512,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t75","bn",["t74"],[512,80,80],1024,"layer2.3.bn3",{}],["t76","add",["t75","t67"],[512,80,80],0,"",{"name":"add"}],["t77","act",["t76"],[512,80,80],0,"layer2.3.relu",{"act":"ReLU"}],["t78","conv",["t77"],[256,80,80],131072,"layer3.0.conv1",{"c1":512,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t79","bn",["t78"],[256,80,80],512,"layer3.0.bn1",{}],["t80","act",["t79"],[256,80,80],0,"layer3.0.relu",{"act":"ReLU"}],["t81","conv",["t80"],[256,40,40],589824,"layer3.0.conv2",{"c1":256,"c2":256,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t82","bn",["t81"],[256,40,40],512,"layer3.0.bn2",{}],["t83","act",["t82"],[256,40,40],0,"layer3.0.relu",{"act":"ReLU"}],["t84","conv",["t83"],[1024,40,40],262144,"layer3.0.conv3",{"c1":256,"c2":1024,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t85","bn",["t84"],[1024,40,40],2048,"layer3.0.bn3",{}],["t86","conv",["t77"],[1024,40,40],524288,"layer3.0.downsample.0",{"c1":512,"c2":1024,"k":1,"s":2,"p":0,"g":1,"d":1,"bias":false}],["t87","bn",["t86"],[1024,40,40],2048,"layer3.0.downsample.1",{}],["t88","add",["t85","t87"],[1024,40,40],0,"",{"name":"add"}],["t89","act",["t88"],[1024,40,40],0,"layer3.0.relu",{"act":"ReLU"}],["t90","conv",["t89"],[256,40,40],262144,"layer3.1.conv1",{"c1":1024,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t91","bn",["t90"],[256,40,40],512,"layer3.1.bn1",{}],["t92","act",["t91"],[256,40,40],0,"layer3.1.relu",{"act":"ReLU"}],["t93","conv",["t92"],[256,40,40],589824,"layer3.1.conv2",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t94","bn",["t93"],[256,40,40],512,"layer3.1.bn2",{}],["t95","act",["t94"],[256,40,40],0,"layer3.1.relu",{"act":"ReLU"}],["t96","conv",["t95"],[1024,40,40],262144,"layer3.1.conv3",{"c1":256,"c2":1024,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t97","bn",["t96"],[1024,40,40],2048,"layer3.1.bn3",{}],["t98","add",["t97","t89"],[1024,40,40],0,"",{"name":"add"}],["t99","act",["t98"],[1024,40,40],0,"layer3.1.relu",{"act":"ReLU"}],["t100","conv",["t99"],[256,40,40],262144,"layer3.2.conv1",{"c1":1024,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t101","bn",["t100"],[256,40,40],512,"layer3.2.bn1",{}],["t102","act",["t101"],[256,40,40],0,"layer3.2.relu",{"act":"ReLU"}],["t103","conv",["t102"],[256,40,40],589824,"layer3.2.conv2",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t104","bn",["t103"],[256,40,40],512,"layer3.2.bn2",{}],["t105","act",["t104"],[256,40,40],0,"layer3.2.relu",{"act":"ReLU"}],["t106","conv",["t105"],[1024,40,40],262144,"layer3.2.conv3",{"c1":256,"c2":1024,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t107","bn",["t106"],[1024,40,40],2048,"layer3.2.bn3",{}],["t108","add",["t107","t99"],[1024,40,40],0,"",{"name":"add"}],["t109","act",["t108"],[1024,40,40],0,"layer3.2.relu",{"act":"ReLU"}],["t110","conv",["t109"],[256,40,40],262144,"layer3.3.conv1",{"c1":1024,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t111","bn",["t110"],[256,40,40],512,"layer3.3.bn1",{}],["t112","act",["t111"],[256,40,40],0,"layer3.3.relu",{"act":"ReLU"}],["t113","conv",["t112"],[256,40,40],589824,"layer3.3.conv2",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t114","bn",["t113"],[256,40,40],512,"layer3.3.bn2",{}],["t115","act",["t114"],[256,40,40],0,"layer3.3.relu",{"act":"ReLU"}],["t116","conv",["t115"],[1024,40,40],262144,"layer3.3.conv3",{"c1":256,"c2":1024,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t117","bn",["t116"],[1024,40,40],2048,"layer3.3.bn3",{}],["t118","add",["t117","t109"],[1024,40,40],0,"",{"name":"add"}],["t119","act",["t118"],[1024,40,40],0,"layer3.3.relu",{"act":"ReLU"}],["t120","conv",["t119"],[256,40,40],262144,"layer3.4.conv1",{"c1":1024,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t121","bn",["t120"],[256,40,40],512,"layer3.4.bn1",{}],["t122","act",["t121"],[256,40,40],0,"layer3.4.relu",{"act":"ReLU"}],["t123","conv",["t122"],[256,40,40],589824,"layer3.4.conv2",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t124","bn",["t123"],[256,40,40],512,"layer3.4.bn2",{}],["t125","act",["t124"],[256,40,40],0,"layer3.4.relu",{"act":"ReLU"}],["t126","conv",["t125"],[1024,40,40],262144,"layer3.4.conv3",{"c1":256,"c2":1024,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t127","bn",["t126"],[1024,40,40],2048,"layer3.4.bn3",{}],["t128","add",["t127","t119"],[1024,40,40],0,"",{"name":"add"}],["t129","act",["t128"],[1024,40,40],0,"layer3.4.relu",{"act":"ReLU"}],["t130","conv",["t129"],[256,40,40],262144,"layer3.5.conv1",{"c1":1024,"c2":256,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t131","bn",["t130"],[256,40,40],512,"layer3.5.bn1",{}],["t132","act",["t131"],[256,40,40],0,"layer3.5.relu",{"act":"ReLU"}],["t133","conv",["t132"],[256,40,40],589824,"layer3.5.conv2",{"c1":256,"c2":256,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t134","bn",["t133"],[256,40,40],512,"layer3.5.bn2",{}],["t135","act",["t134"],[256,40,40],0,"layer3.5.relu",{"act":"ReLU"}],["t136","conv",["t135"],[1024,40,40],262144,"layer3.5.conv3",{"c1":256,"c2":1024,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t137","bn",["t136"],[1024,40,40],2048,"layer3.5.bn3",{}],["t138","add",["t137","t129"],[1024,40,40],0,"",{"name":"add"}],["t139","act",["t138"],[1024,40,40],0,"layer3.5.relu",{"act":"ReLU"}],["t140","conv",["t139"],[512,40,40],524288,"layer4.0.conv1",{"c1":1024,"c2":512,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t141","bn",["t140"],[512,40,40],1024,"layer4.0.bn1",{}],["t142","act",["t141"],[512,40,40],0,"layer4.0.relu",{"act":"ReLU"}],["t143","conv",["t142"],[512,20,20],2359296,"layer4.0.conv2",{"c1":512,"c2":512,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t144","bn",["t143"],[512,20,20],1024,"layer4.0.bn2",{}],["t145","act",["t144"],[512,20,20],0,"layer4.0.relu",{"act":"ReLU"}],["t146","conv",["t145"],[2048,20,20],1048576,"layer4.0.conv3",{"c1":512,"c2":2048,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t147","bn",["t146"],[2048,20,20],4096,"layer4.0.bn3",{}],["t148","conv",["t139"],[2048,20,20],2097152,"layer4.0.downsample.0",{"c1":1024,"c2":2048,"k":1,"s":2,"p":0,"g":1,"d":1,"bias":false}],["t149","bn",["t148"],[2048,20,20],4096,"layer4.0.downsample.1",{}],["t150","add",["t147","t149"],[2048,20,20],0,"",{"name":"add"}],["t151","act",["t150"],[2048,20,20],0,"layer4.0.relu",{"act":"ReLU"}],["t152","conv",["t151"],[512,20,20],1048576,"layer4.1.conv1",{"c1":2048,"c2":512,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t153","bn",["t152"],[512,20,20],1024,"layer4.1.bn1",{}],["t154","act",["t153"],[512,20,20],0,"layer4.1.relu",{"act":"ReLU"}],["t155","conv",["t154"],[512,20,20],2359296,"layer4.1.conv2",{"c1":512,"c2":512,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t156","bn",["t155"],[512,20,20],1024,"layer4.1.bn2",{}],["t157","act",["t156"],[512,20,20],0,"layer4.1.relu",{"act":"ReLU"}],["t158","conv",["t157"],[2048,20,20],1048576,"layer4.1.conv3",{"c1":512,"c2":2048,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t159","bn",["t158"],[2048,20,20],4096,"layer4.1.bn3",{}],["t160","add",["t159","t151"],[2048,20,20],0,"",{"name":"add"}],["t161","act",["t160"],[2048,20,20],0,"layer4.1.relu",{"act":"ReLU"}],["t162","conv",["t161"],[512,20,20],1048576,"layer4.2.conv1",{"c1":2048,"c2":512,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t163","bn",["t162"],[512,20,20],1024,"layer4.2.bn1",{}],["t164","act",["t163"],[512,20,20],0,"layer4.2.relu",{"act":"ReLU"}],["t165","conv",["t164"],[512,20,20],2359296,"layer4.2.conv2",{"c1":512,"c2":512,"k":3,"s":1,"p":1,"g":1,"d":1,"bias":false}],["t166","bn",["t165"],[512,20,20],1024,"layer4.2.bn2",{}],["t167","act",["t166"],[512,20,20],0,"layer4.2.relu",{"act":"ReLU"}],["t168","conv",["t167"],[2048,20,20],1048576,"layer4.2.conv3",{"c1":512,"c2":2048,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t169","bn",["t168"],[2048,20,20],4096,"layer4.2.bn3",{}],["t170","add",["t169","t161"],[2048,20,20],0,"",{"name":"add"}],["t171","act",["t170"],[2048,20,20],0,"layer4.2.relu",{"act":"ReLU"}]] },
  { kind: 'torchvision', name: 'mobilenet_v3_large', label: 'MobileNetV3-Large', input: 640, preset: true, outputs: [[0, 'features.0', 16, 2, 464, 50790400, 't2'], [1, 'features.1', 16, 2, 928, 104857600, 't8'], [2, 'features.2', 24, 4, 4368, 299008000, 't16'], [3, 'features.3', 24, 4, 8808, 421273600, 't25'], [4, 'features.4', 40, 8, 19136, 506166728, 't39'], [5, 'features.5', 40, 8, 40128, 594750528, 't54'], [6, 'features.6', 40, 8, 61120, 683334328, 't69'], [7, 'features.7', 80, 16, 93200, 787142328, 't77'], [8, 'features.8', 80, 16, 127960, 844294328, 't86'], [9, 'features.9', 80, 16, 159952, 896915128, 't95'], [10, 'features.10', 80, 16, 191944, 949535928, 't104'], [11, 'features.11', 112, 16, 406368, 1111648408, 't118'], [12, 'features.12', 112, 16, 792488, 1372790072, 't133'], [13, 'features.13', 160, 32, 1221712, 1549067736, 't147'], [14, 'features.14', 160, 32, 2019072, 1685721496, 't162'], [15, 'features.15', 160, 32, 2816432, 1822375256, 't177'], [16, 'features.16', 960, 32, 2971952, 1885351256, 't180']], graph: [["t0","conv",["in"],[16,320,320],432,"features.0.0",{"c1":3,"c2":16,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t1","bn",["t0"],[16,320,320],32,"features.0.1",{}],["t2","act",["t1"],[16,320,320],0,"features.0.2",{"act":"Hardswish"}],["t3","conv",["t2"],[16,320,320],144,"features.1.block.0.0",{"c1":16,"c2":16,"k":3,"s":1,"p":1,"g":16,"d":1,"bias":false}],["t4","bn",["t3"],[16,320,320],32,"features.1.block.0.1",{}],["t5","act",["t4"],[16,320,320],0,"features.1.block.0.2",{"act":"ReLU"}],["t6","conv",["t5"],[16,320,320],256,"features.1.block.1.0",{"c1":16,"c2":16,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t7","bn",["t6"],[16,320,320],32,"features.1.block.1.1",{}],["t8","add",["t7","t2"],[16,320,320],0,"",{"name":"add"}],["t9","conv",["t8"],[64,320,320],1024,"features.2.block.0.0",{"c1":16,"c2":64,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t10","bn",["t9"],[64,320,320],128,"features.2.block.0.1",{}],["t11","act",["t10"],[64,320,320],0,"features.2.block.0.2",{"act":"ReLU"}],["t12","conv",["t11"],[64,160,160],576,"features.2.block.1.0",{"c1":64,"c2":64,"k":3,"s":2,"p":1,"g":64,"d":1,"bias":false}],["t13","bn",["t12"],[64,160,160],128,"features.2.block.1.1",{}],["t14","act",["t13"],[64,160,160],0,"features.2.block.1.2",{"act":"ReLU"}],["t15","conv",["t14"],[24,160,160],1536,"features.2.block.2.0",{"c1":64,"c2":24,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t16","bn",["t15"],[24,160,160],48,"features.2.block.2.1",{}],["t17","conv",["t16"],[72,160,160],1728,"features.3.block.0.0",{"c1":24,"c2":72,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t18","bn",["t17"],[72,160,160],144,"features.3.block.0.1",{}],["t19","act",["t18"],[72,160,160],0,"features.3.block.0.2",{"act":"ReLU"}],["t20","conv",["t19"],[72,160,160],648,"features.3.block.1.0",{"c1":72,"c2":72,"k":3,"s":1,"p":1,"g":72,"d":1,"bias":false}],["t21","bn",["t20"],[72,160,160],144,"features.3.block.1.1",{}],["t22","act",["t21"],[72,160,160],0,"features.3.block.1.2",{"act":"ReLU"}],["t23","conv",["t22"],[24,160,160],1728,"features.3.block.2.0",{"c1":72,"c2":24,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t24","bn",["t23"],[24,160,160],48,"features.3.block.2.1",{}],["t25","add",["t24","t16"],[24,160,160],0,"",{"name":"add"}],["t26","conv",["t25"],[72,160,160],1728,"features.4.block.0.0",{"c1":24,"c2":72,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t27","bn",["t26"],[72,160,160],144,"features.4.block.0.1",{}],["t28","act",["t27"],[72,160,160],0,"features.4.block.0.2",{"act":"ReLU"}],["t29","conv",["t28"],[72,80,80],1800,"features.4.block.1.0",{"c1":72,"c2":72,"k":5,"s":2,"p":2,"g":72,"d":1,"bias":false}],["t30","bn",["t29"],[72,80,80],144,"features.4.block.1.1",{}],["t31","act",["t30"],[72,80,80],0,"features.4.block.1.2",{"act":"ReLU"}],["t32","mean",["t31"],[72,1,1],0,"features.4.block.2.avgpool",{}],["t33","conv",["t32"],[24,1,1],1752,"features.4.block.2.fc1",{"c1":72,"c2":24,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t34","act",["t33"],[24,1,1],0,"features.4.block.2.activation",{"act":"ReLU"}],["t35","conv",["t34"],[72,1,1],1800,"features.4.block.2.fc2",{"c1":24,"c2":72,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t36","act",["t35"],[72,1,1],0,"features.4.block.2.scale_activation",{"act":"Hardsigmoid"}],["t37","mul",["t36","t31"],[72,80,80],0,"",{"name":"mul"}],["t38","conv",["t37"],[40,80,80],2880,"features.4.block.3.0",{"c1":72,"c2":40,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t39","bn",["t38"],[40,80,80],80,"features.4.block.3.1",{}],["t40","conv",["t39"],[120,80,80],4800,"features.5.block.0.0",{"c1":40,"c2":120,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t41","bn",["t40"],[120,80,80],240,"features.5.block.0.1",{}],["t42","act",["t41"],[120,80,80],0,"features.5.block.0.2",{"act":"ReLU"}],["t43","conv",["t42"],[120,80,80],3000,"features.5.block.1.0",{"c1":120,"c2":120,"k":5,"s":1,"p":2,"g":120,"d":1,"bias":false}],["t44","bn",["t43"],[120,80,80],240,"features.5.block.1.1",{}],["t45","act",["t44"],[120,80,80],0,"features.5.block.1.2",{"act":"ReLU"}],["t46","mean",["t45"],[120,1,1],0,"features.5.block.2.avgpool",{}],["t47","conv",["t46"],[32,1,1],3872,"features.5.block.2.fc1",{"c1":120,"c2":32,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t48","act",["t47"],[32,1,1],0,"features.5.block.2.activation",{"act":"ReLU"}],["t49","conv",["t48"],[120,1,1],3960,"features.5.block.2.fc2",{"c1":32,"c2":120,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t50","act",["t49"],[120,1,1],0,"features.5.block.2.scale_activation",{"act":"Hardsigmoid"}],["t51","mul",["t50","t45"],[120,80,80],0,"",{"name":"mul"}],["t52","conv",["t51"],[40,80,80],4800,"features.5.block.3.0",{"c1":120,"c2":40,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t53","bn",["t52"],[40,80,80],80,"features.5.block.3.1",{}],["t54","add",["t53","t39"],[40,80,80],0,"",{"name":"add"}],["t55","conv",["t54"],[120,80,80],4800,"features.6.block.0.0",{"c1":40,"c2":120,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t56","bn",["t55"],[120,80,80],240,"features.6.block.0.1",{}],["t57","act",["t56"],[120,80,80],0,"features.6.block.0.2",{"act":"ReLU"}],["t58","conv",["t57"],[120,80,80],3000,"features.6.block.1.0",{"c1":120,"c2":120,"k":5,"s":1,"p":2,"g":120,"d":1,"bias":false}],["t59","bn",["t58"],[120,80,80],240,"features.6.block.1.1",{}],["t60","act",["t59"],[120,80,80],0,"features.6.block.1.2",{"act":"ReLU"}],["t61","mean",["t60"],[120,1,1],0,"features.6.block.2.avgpool",{}],["t62","conv",["t61"],[32,1,1],3872,"features.6.block.2.fc1",{"c1":120,"c2":32,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t63","act",["t62"],[32,1,1],0,"features.6.block.2.activation",{"act":"ReLU"}],["t64","conv",["t63"],[120,1,1],3960,"features.6.block.2.fc2",{"c1":32,"c2":120,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t65","act",["t64"],[120,1,1],0,"features.6.block.2.scale_activation",{"act":"Hardsigmoid"}],["t66","mul",["t65","t60"],[120,80,80],0,"",{"name":"mul"}],["t67","conv",["t66"],[40,80,80],4800,"features.6.block.3.0",{"c1":120,"c2":40,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t68","bn",["t67"],[40,80,80],80,"features.6.block.3.1",{}],["t69","add",["t68","t54"],[40,80,80],0,"",{"name":"add"}],["t70","conv",["t69"],[240,80,80],9600,"features.7.block.0.0",{"c1":40,"c2":240,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t71","bn",["t70"],[240,80,80],480,"features.7.block.0.1",{}],["t72","act",["t71"],[240,80,80],0,"features.7.block.0.2",{"act":"Hardswish"}],["t73","conv",["t72"],[240,40,40],2160,"features.7.block.1.0",{"c1":240,"c2":240,"k":3,"s":2,"p":1,"g":240,"d":1,"bias":false}],["t74","bn",["t73"],[240,40,40],480,"features.7.block.1.1",{}],["t75","act",["t74"],[240,40,40],0,"features.7.block.1.2",{"act":"Hardswish"}],["t76","conv",["t75"],[80,40,40],19200,"features.7.block.2.0",{"c1":240,"c2":80,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t77","bn",["t76"],[80,40,40],160,"features.7.block.2.1",{}],["t78","conv",["t77"],[200,40,40],16000,"features.8.block.0.0",{"c1":80,"c2":200,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t79","bn",["t78"],[200,40,40],400,"features.8.block.0.1",{}],["t80","act",["t79"],[200,40,40],0,"features.8.block.0.2",{"act":"Hardswish"}],["t81","conv",["t80"],[200,40,40],1800,"features.8.block.1.0",{"c1":200,"c2":200,"k":3,"s":1,"p":1,"g":200,"d":1,"bias":false}],["t82","bn",["t81"],[200,40,40],400,"features.8.block.1.1",{}],["t83","act",["t82"],[200,40,40],0,"features.8.block.1.2",{"act":"Hardswish"}],["t84","conv",["t83"],[80,40,40],16000,"features.8.block.2.0",{"c1":200,"c2":80,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t85","bn",["t84"],[80,40,40],160,"features.8.block.2.1",{}],["t86","add",["t85","t77"],[80,40,40],0,"",{"name":"add"}],["t87","conv",["t86"],[184,40,40],14720,"features.9.block.0.0",{"c1":80,"c2":184,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t88","bn",["t87"],[184,40,40],368,"features.9.block.0.1",{}],["t89","act",["t88"],[184,40,40],0,"features.9.block.0.2",{"act":"Hardswish"}],["t90","conv",["t89"],[184,40,40],1656,"features.9.block.1.0",{"c1":184,"c2":184,"k":3,"s":1,"p":1,"g":184,"d":1,"bias":false}],["t91","bn",["t90"],[184,40,40],368,"features.9.block.1.1",{}],["t92","act",["t91"],[184,40,40],0,"features.9.block.1.2",{"act":"Hardswish"}],["t93","conv",["t92"],[80,40,40],14720,"features.9.block.2.0",{"c1":184,"c2":80,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t94","bn",["t93"],[80,40,40],160,"features.9.block.2.1",{}],["t95","add",["t94","t86"],[80,40,40],0,"",{"name":"add"}],["t96","conv",["t95"],[184,40,40],14720,"features.10.block.0.0",{"c1":80,"c2":184,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t97","bn",["t96"],[184,40,40],368,"features.10.block.0.1",{}],["t98","act",["t97"],[184,40,40],0,"features.10.block.0.2",{"act":"Hardswish"}],["t99","conv",["t98"],[184,40,40],1656,"features.10.block.1.0",{"c1":184,"c2":184,"k":3,"s":1,"p":1,"g":184,"d":1,"bias":false}],["t100","bn",["t99"],[184,40,40],368,"features.10.block.1.1",{}],["t101","act",["t100"],[184,40,40],0,"features.10.block.1.2",{"act":"Hardswish"}],["t102","conv",["t101"],[80,40,40],14720,"features.10.block.2.0",{"c1":184,"c2":80,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t103","bn",["t102"],[80,40,40],160,"features.10.block.2.1",{}],["t104","add",["t103","t95"],[80,40,40],0,"",{"name":"add"}],["t105","conv",["t104"],[480,40,40],38400,"features.11.block.0.0",{"c1":80,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t106","bn",["t105"],[480,40,40],960,"features.11.block.0.1",{}],["t107","act",["t106"],[480,40,40],0,"features.11.block.0.2",{"act":"Hardswish"}],["t108","conv",["t107"],[480,40,40],4320,"features.11.block.1.0",{"c1":480,"c2":480,"k":3,"s":1,"p":1,"g":480,"d":1,"bias":false}],["t109","bn",["t108"],[480,40,40],960,"features.11.block.1.1",{}],["t110","act",["t109"],[480,40,40],0,"features.11.block.1.2",{"act":"Hardswish"}],["t111","mean",["t110"],[480,1,1],0,"features.11.block.2.avgpool",{}],["t112","conv",["t111"],[120,1,1],57720,"features.11.block.2.fc1",{"c1":480,"c2":120,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t113","act",["t112"],[120,1,1],0,"features.11.block.2.activation",{"act":"ReLU"}],["t114","conv",["t113"],[480,1,1],58080,"features.11.block.2.fc2",{"c1":120,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t115","act",["t114"],[480,1,1],0,"features.11.block.2.scale_activation",{"act":"Hardsigmoid"}],["t116","mul",["t115","t110"],[480,40,40],0,"",{"name":"mul"}],["t117","conv",["t116"],[112,40,40],53760,"features.11.block.3.0",{"c1":480,"c2":112,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t118","bn",["t117"],[112,40,40],224,"features.11.block.3.1",{}],["t119","conv",["t118"],[672,40,40],75264,"features.12.block.0.0",{"c1":112,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t120","bn",["t119"],[672,40,40],1344,"features.12.block.0.1",{}],["t121","act",["t120"],[672,40,40],0,"features.12.block.0.2",{"act":"Hardswish"}],["t122","conv",["t121"],[672,40,40],6048,"features.12.block.1.0",{"c1":672,"c2":672,"k":3,"s":1,"p":1,"g":672,"d":1,"bias":false}],["t123","bn",["t122"],[672,40,40],1344,"features.12.block.1.1",{}],["t124","act",["t123"],[672,40,40],0,"features.12.block.1.2",{"act":"Hardswish"}],["t125","mean",["t124"],[672,1,1],0,"features.12.block.2.avgpool",{}],["t126","conv",["t125"],[168,1,1],113064,"features.12.block.2.fc1",{"c1":672,"c2":168,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t127","act",["t126"],[168,1,1],0,"features.12.block.2.activation",{"act":"ReLU"}],["t128","conv",["t127"],[672,1,1],113568,"features.12.block.2.fc2",{"c1":168,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t129","act",["t128"],[672,1,1],0,"features.12.block.2.scale_activation",{"act":"Hardsigmoid"}],["t130","mul",["t129","t124"],[672,40,40],0,"",{"name":"mul"}],["t131","conv",["t130"],[112,40,40],75264,"features.12.block.3.0",{"c1":672,"c2":112,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t132","bn",["t131"],[112,40,40],224,"features.12.block.3.1",{}],["t133","add",["t132","t118"],[112,40,40],0,"",{"name":"add"}],["t134","conv",["t133"],[672,40,40],75264,"features.13.block.0.0",{"c1":112,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t135","bn",["t134"],[672,40,40],1344,"features.13.block.0.1",{}],["t136","act",["t135"],[672,40,40],0,"features.13.block.0.2",{"act":"Hardswish"}],["t137","conv",["t136"],[672,20,20],16800,"features.13.block.1.0",{"c1":672,"c2":672,"k":5,"s":2,"p":2,"g":672,"d":1,"bias":false}],["t138","bn",["t137"],[672,20,20],1344,"features.13.block.1.1",{}],["t139","act",["t138"],[672,20,20],0,"features.13.block.1.2",{"act":"Hardswish"}],["t140","mean",["t139"],[672,1,1],0,"features.13.block.2.avgpool",{}],["t141","conv",["t140"],[168,1,1],113064,"features.13.block.2.fc1",{"c1":672,"c2":168,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t142","act",["t141"],[168,1,1],0,"features.13.block.2.activation",{"act":"ReLU"}],["t143","conv",["t142"],[672,1,1],113568,"features.13.block.2.fc2",{"c1":168,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t144","act",["t143"],[672,1,1],0,"features.13.block.2.scale_activation",{"act":"Hardsigmoid"}],["t145","mul",["t144","t139"],[672,20,20],0,"",{"name":"mul"}],["t146","conv",["t145"],[160,20,20],107520,"features.13.block.3.0",{"c1":672,"c2":160,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t147","bn",["t146"],[160,20,20],320,"features.13.block.3.1",{}],["t148","conv",["t147"],[960,20,20],153600,"features.14.block.0.0",{"c1":160,"c2":960,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t149","bn",["t148"],[960,20,20],1920,"features.14.block.0.1",{}],["t150","act",["t149"],[960,20,20],0,"features.14.block.0.2",{"act":"Hardswish"}],["t151","conv",["t150"],[960,20,20],24000,"features.14.block.1.0",{"c1":960,"c2":960,"k":5,"s":1,"p":2,"g":960,"d":1,"bias":false}],["t152","bn",["t151"],[960,20,20],1920,"features.14.block.1.1",{}],["t153","act",["t152"],[960,20,20],0,"features.14.block.1.2",{"act":"Hardswish"}],["t154","mean",["t153"],[960,1,1],0,"features.14.block.2.avgpool",{}],["t155","conv",["t154"],[240,1,1],230640,"features.14.block.2.fc1",{"c1":960,"c2":240,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t156","act",["t155"],[240,1,1],0,"features.14.block.2.activation",{"act":"ReLU"}],["t157","conv",["t156"],[960,1,1],231360,"features.14.block.2.fc2",{"c1":240,"c2":960,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t158","act",["t157"],[960,1,1],0,"features.14.block.2.scale_activation",{"act":"Hardsigmoid"}],["t159","mul",["t158","t153"],[960,20,20],0,"",{"name":"mul"}],["t160","conv",["t159"],[160,20,20],153600,"features.14.block.3.0",{"c1":960,"c2":160,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t161","bn",["t160"],[160,20,20],320,"features.14.block.3.1",{}],["t162","add",["t161","t147"],[160,20,20],0,"",{"name":"add"}],["t163","conv",["t162"],[960,20,20],153600,"features.15.block.0.0",{"c1":160,"c2":960,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t164","bn",["t163"],[960,20,20],1920,"features.15.block.0.1",{}],["t165","act",["t164"],[960,20,20],0,"features.15.block.0.2",{"act":"Hardswish"}],["t166","conv",["t165"],[960,20,20],24000,"features.15.block.1.0",{"c1":960,"c2":960,"k":5,"s":1,"p":2,"g":960,"d":1,"bias":false}],["t167","bn",["t166"],[960,20,20],1920,"features.15.block.1.1",{}],["t168","act",["t167"],[960,20,20],0,"features.15.block.1.2",{"act":"Hardswish"}],["t169","mean",["t168"],[960,1,1],0,"features.15.block.2.avgpool",{}],["t170","conv",["t169"],[240,1,1],230640,"features.15.block.2.fc1",{"c1":960,"c2":240,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t171","act",["t170"],[240,1,1],0,"features.15.block.2.activation",{"act":"ReLU"}],["t172","conv",["t171"],[960,1,1],231360,"features.15.block.2.fc2",{"c1":240,"c2":960,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t173","act",["t172"],[960,1,1],0,"features.15.block.2.scale_activation",{"act":"Hardsigmoid"}],["t174","mul",["t173","t168"],[960,20,20],0,"",{"name":"mul"}],["t175","conv",["t174"],[160,20,20],153600,"features.15.block.3.0",{"c1":960,"c2":160,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t176","bn",["t175"],[160,20,20],320,"features.15.block.3.1",{}],["t177","add",["t176","t162"],[160,20,20],0,"",{"name":"add"}],["t178","conv",["t177"],[960,20,20],153600,"features.16.0",{"c1":160,"c2":960,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t179","bn",["t178"],[960,20,20],1920,"features.16.1",{}],["t180","act",["t179"],[960,20,20],0,"features.16.2",{"act":"Hardswish"}]] },
  { kind: 'torchvision', name: 'efficientnet_b0', label: 'EfficientNet-B0', input: 640, preset: true, outputs: [[0, 'features.0', 32, 2, 928, 101580800, 't2'], [1, 'features.1', 16, 2, 2376, 206438944, 't13'], [2, 'features.2', 24, 4, 19090, 744656080, 't43'], [3, 'features.3', 40, 8, 65730, 1089546192, 't73'], [4, 'features.4', 80, 16, 308660, 1468214592, 't119'], [5, 'features.5', 112, 16, 851808, 2198832480, 't165'], [6, 'features.6', 192, 32, 2878156, 2962674816, 't227'], [7, 'features.7', 320, 32, 3595388, 3207522560, 't241'], [8, 'features.8', 1280, 32, 4007548, 3373410560, 't244']], graph: [["t0","conv",["in"],[32,320,320],864,"features.0.0",{"c1":3,"c2":32,"k":3,"s":2,"p":1,"g":1,"d":1,"bias":false}],["t1","bn",["t0"],[32,320,320],64,"features.0.1",{}],["t2","act",["t1"],[32,320,320],0,"features.0.2",{"act":"SiLU"}],["t3","conv",["t2"],[32,320,320],288,"features.1.0.block.0.0",{"c1":32,"c2":32,"k":3,"s":1,"p":1,"g":32,"d":1,"bias":false}],["t4","bn",["t3"],[32,320,320],64,"features.1.0.block.0.1",{}],["t5","act",["t4"],[32,320,320],0,"features.1.0.block.0.2",{"act":"SiLU"}],["t6","mean",["t5"],[32,1,1],0,"features.1.0.block.1.avgpool",{}],["t7","conv",["t6"],[8,1,1],264,"features.1.0.block.1.fc1",{"c1":32,"c2":8,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t8","act",["t7"],[8,1,1],0,"features.1.0.block.1.activation",{"act":"SiLU"}],["t9","conv",["t8"],[32,1,1],288,"features.1.0.block.1.fc2",{"c1":8,"c2":32,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t10","act",["t9"],[32,1,1],0,"features.1.0.block.1.scale_activation",{"act":"Sigmoid"}],["t11","mul",["t10","t5"],[32,320,320],0,"",{"name":"mul"}],["t12","conv",["t11"],[16,320,320],512,"features.1.0.block.2.0",{"c1":32,"c2":16,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t13","bn",["t12"],[16,320,320],32,"features.1.0.block.2.1",{}],["t14","conv",["t13"],[96,320,320],1536,"features.2.0.block.0.0",{"c1":16,"c2":96,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t15","bn",["t14"],[96,320,320],192,"features.2.0.block.0.1",{}],["t16","act",["t15"],[96,320,320],0,"features.2.0.block.0.2",{"act":"SiLU"}],["t17","conv",["t16"],[96,160,160],864,"features.2.0.block.1.0",{"c1":96,"c2":96,"k":3,"s":2,"p":1,"g":96,"d":1,"bias":false}],["t18","bn",["t17"],[96,160,160],192,"features.2.0.block.1.1",{}],["t19","act",["t18"],[96,160,160],0,"features.2.0.block.1.2",{"act":"SiLU"}],["t20","mean",["t19"],[96,1,1],0,"features.2.0.block.2.avgpool",{}],["t21","conv",["t20"],[4,1,1],388,"features.2.0.block.2.fc1",{"c1":96,"c2":4,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t22","act",["t21"],[4,1,1],0,"features.2.0.block.2.activation",{"act":"SiLU"}],["t23","conv",["t22"],[96,1,1],480,"features.2.0.block.2.fc2",{"c1":4,"c2":96,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t24","act",["t23"],[96,1,1],0,"features.2.0.block.2.scale_activation",{"act":"Sigmoid"}],["t25","mul",["t24","t19"],[96,160,160],0,"",{"name":"mul"}],["t26","conv",["t25"],[24,160,160],2304,"features.2.0.block.3.0",{"c1":96,"c2":24,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t27","bn",["t26"],[24,160,160],48,"features.2.0.block.3.1",{}],["t28","conv",["t27"],[144,160,160],3456,"features.2.1.block.0.0",{"c1":24,"c2":144,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t29","bn",["t28"],[144,160,160],288,"features.2.1.block.0.1",{}],["t30","act",["t29"],[144,160,160],0,"features.2.1.block.0.2",{"act":"SiLU"}],["t31","conv",["t30"],[144,160,160],1296,"features.2.1.block.1.0",{"c1":144,"c2":144,"k":3,"s":1,"p":1,"g":144,"d":1,"bias":false}],["t32","bn",["t31"],[144,160,160],288,"features.2.1.block.1.1",{}],["t33","act",["t32"],[144,160,160],0,"features.2.1.block.1.2",{"act":"SiLU"}],["t34","mean",["t33"],[144,1,1],0,"features.2.1.block.2.avgpool",{}],["t35","conv",["t34"],[6,1,1],870,"features.2.1.block.2.fc1",{"c1":144,"c2":6,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t36","act",["t35"],[6,1,1],0,"features.2.1.block.2.activation",{"act":"SiLU"}],["t37","conv",["t36"],[144,1,1],1008,"features.2.1.block.2.fc2",{"c1":6,"c2":144,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t38","act",["t37"],[144,1,1],0,"features.2.1.block.2.scale_activation",{"act":"Sigmoid"}],["t39","mul",["t38","t33"],[144,160,160],0,"",{"name":"mul"}],["t40","conv",["t39"],[24,160,160],3456,"features.2.1.block.3.0",{"c1":144,"c2":24,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t41","bn",["t40"],[24,160,160],48,"features.2.1.block.3.1",{}],["t43","add",["t41","t27"],[24,160,160],0,"",{"name":"add"}],["t44","conv",["t43"],[144,160,160],3456,"features.3.0.block.0.0",{"c1":24,"c2":144,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t45","bn",["t44"],[144,160,160],288,"features.3.0.block.0.1",{}],["t46","act",["t45"],[144,160,160],0,"features.3.0.block.0.2",{"act":"SiLU"}],["t47","conv",["t46"],[144,80,80],3600,"features.3.0.block.1.0",{"c1":144,"c2":144,"k":5,"s":2,"p":2,"g":144,"d":1,"bias":false}],["t48","bn",["t47"],[144,80,80],288,"features.3.0.block.1.1",{}],["t49","act",["t48"],[144,80,80],0,"features.3.0.block.1.2",{"act":"SiLU"}],["t50","mean",["t49"],[144,1,1],0,"features.3.0.block.2.avgpool",{}],["t51","conv",["t50"],[6,1,1],870,"features.3.0.block.2.fc1",{"c1":144,"c2":6,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t52","act",["t51"],[6,1,1],0,"features.3.0.block.2.activation",{"act":"SiLU"}],["t53","conv",["t52"],[144,1,1],1008,"features.3.0.block.2.fc2",{"c1":6,"c2":144,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t54","act",["t53"],[144,1,1],0,"features.3.0.block.2.scale_activation",{"act":"Sigmoid"}],["t55","mul",["t54","t49"],[144,80,80],0,"",{"name":"mul"}],["t56","conv",["t55"],[40,80,80],5760,"features.3.0.block.3.0",{"c1":144,"c2":40,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t57","bn",["t56"],[40,80,80],80,"features.3.0.block.3.1",{}],["t58","conv",["t57"],[240,80,80],9600,"features.3.1.block.0.0",{"c1":40,"c2":240,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t59","bn",["t58"],[240,80,80],480,"features.3.1.block.0.1",{}],["t60","act",["t59"],[240,80,80],0,"features.3.1.block.0.2",{"act":"SiLU"}],["t61","conv",["t60"],[240,80,80],6000,"features.3.1.block.1.0",{"c1":240,"c2":240,"k":5,"s":1,"p":2,"g":240,"d":1,"bias":false}],["t62","bn",["t61"],[240,80,80],480,"features.3.1.block.1.1",{}],["t63","act",["t62"],[240,80,80],0,"features.3.1.block.1.2",{"act":"SiLU"}],["t64","mean",["t63"],[240,1,1],0,"features.3.1.block.2.avgpool",{}],["t65","conv",["t64"],[10,1,1],2410,"features.3.1.block.2.fc1",{"c1":240,"c2":10,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t66","act",["t65"],[10,1,1],0,"features.3.1.block.2.activation",{"act":"SiLU"}],["t67","conv",["t66"],[240,1,1],2640,"features.3.1.block.2.fc2",{"c1":10,"c2":240,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t68","act",["t67"],[240,1,1],0,"features.3.1.block.2.scale_activation",{"act":"Sigmoid"}],["t69","mul",["t68","t63"],[240,80,80],0,"",{"name":"mul"}],["t70","conv",["t69"],[40,80,80],9600,"features.3.1.block.3.0",{"c1":240,"c2":40,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t71","bn",["t70"],[40,80,80],80,"features.3.1.block.3.1",{}],["t73","add",["t71","t57"],[40,80,80],0,"",{"name":"add"}],["t74","conv",["t73"],[240,80,80],9600,"features.4.0.block.0.0",{"c1":40,"c2":240,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t75","bn",["t74"],[240,80,80],480,"features.4.0.block.0.1",{}],["t76","act",["t75"],[240,80,80],0,"features.4.0.block.0.2",{"act":"SiLU"}],["t77","conv",["t76"],[240,40,40],2160,"features.4.0.block.1.0",{"c1":240,"c2":240,"k":3,"s":2,"p":1,"g":240,"d":1,"bias":false}],["t78","bn",["t77"],[240,40,40],480,"features.4.0.block.1.1",{}],["t79","act",["t78"],[240,40,40],0,"features.4.0.block.1.2",{"act":"SiLU"}],["t80","mean",["t79"],[240,1,1],0,"features.4.0.block.2.avgpool",{}],["t81","conv",["t80"],[10,1,1],2410,"features.4.0.block.2.fc1",{"c1":240,"c2":10,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t82","act",["t81"],[10,1,1],0,"features.4.0.block.2.activation",{"act":"SiLU"}],["t83","conv",["t82"],[240,1,1],2640,"features.4.0.block.2.fc2",{"c1":10,"c2":240,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t84","act",["t83"],[240,1,1],0,"features.4.0.block.2.scale_activation",{"act":"Sigmoid"}],["t85","mul",["t84","t79"],[240,40,40],0,"",{"name":"mul"}],["t86","conv",["t85"],[80,40,40],19200,"features.4.0.block.3.0",{"c1":240,"c2":80,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t87","bn",["t86"],[80,40,40],160,"features.4.0.block.3.1",{}],["t88","conv",["t87"],[480,40,40],38400,"features.4.1.block.0.0",{"c1":80,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t89","bn",["t88"],[480,40,40],960,"features.4.1.block.0.1",{}],["t90","act",["t89"],[480,40,40],0,"features.4.1.block.0.2",{"act":"SiLU"}],["t91","conv",["t90"],[480,40,40],4320,"features.4.1.block.1.0",{"c1":480,"c2":480,"k":3,"s":1,"p":1,"g":480,"d":1,"bias":false}],["t92","bn",["t91"],[480,40,40],960,"features.4.1.block.1.1",{}],["t93","act",["t92"],[480,40,40],0,"features.4.1.block.1.2",{"act":"SiLU"}],["t94","mean",["t93"],[480,1,1],0,"features.4.1.block.2.avgpool",{}],["t95","conv",["t94"],[20,1,1],9620,"features.4.1.block.2.fc1",{"c1":480,"c2":20,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t96","act",["t95"],[20,1,1],0,"features.4.1.block.2.activation",{"act":"SiLU"}],["t97","conv",["t96"],[480,1,1],10080,"features.4.1.block.2.fc2",{"c1":20,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t98","act",["t97"],[480,1,1],0,"features.4.1.block.2.scale_activation",{"act":"Sigmoid"}],["t99","mul",["t98","t93"],[480,40,40],0,"",{"name":"mul"}],["t100","conv",["t99"],[80,40,40],38400,"features.4.1.block.3.0",{"c1":480,"c2":80,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t101","bn",["t100"],[80,40,40],160,"features.4.1.block.3.1",{}],["t103","add",["t101","t87"],[80,40,40],0,"",{"name":"add"}],["t104","conv",["t103"],[480,40,40],38400,"features.4.2.block.0.0",{"c1":80,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t105","bn",["t104"],[480,40,40],960,"features.4.2.block.0.1",{}],["t106","act",["t105"],[480,40,40],0,"features.4.2.block.0.2",{"act":"SiLU"}],["t107","conv",["t106"],[480,40,40],4320,"features.4.2.block.1.0",{"c1":480,"c2":480,"k":3,"s":1,"p":1,"g":480,"d":1,"bias":false}],["t108","bn",["t107"],[480,40,40],960,"features.4.2.block.1.1",{}],["t109","act",["t108"],[480,40,40],0,"features.4.2.block.1.2",{"act":"SiLU"}],["t110","mean",["t109"],[480,1,1],0,"features.4.2.block.2.avgpool",{}],["t111","conv",["t110"],[20,1,1],9620,"features.4.2.block.2.fc1",{"c1":480,"c2":20,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t112","act",["t111"],[20,1,1],0,"features.4.2.block.2.activation",{"act":"SiLU"}],["t113","conv",["t112"],[480,1,1],10080,"features.4.2.block.2.fc2",{"c1":20,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t114","act",["t113"],[480,1,1],0,"features.4.2.block.2.scale_activation",{"act":"Sigmoid"}],["t115","mul",["t114","t109"],[480,40,40],0,"",{"name":"mul"}],["t116","conv",["t115"],[80,40,40],38400,"features.4.2.block.3.0",{"c1":480,"c2":80,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t117","bn",["t116"],[80,40,40],160,"features.4.2.block.3.1",{}],["t119","add",["t117","t103"],[80,40,40],0,"",{"name":"add"}],["t120","conv",["t119"],[480,40,40],38400,"features.5.0.block.0.0",{"c1":80,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t121","bn",["t120"],[480,40,40],960,"features.5.0.block.0.1",{}],["t122","act",["t121"],[480,40,40],0,"features.5.0.block.0.2",{"act":"SiLU"}],["t123","conv",["t122"],[480,40,40],12000,"features.5.0.block.1.0",{"c1":480,"c2":480,"k":5,"s":1,"p":2,"g":480,"d":1,"bias":false}],["t124","bn",["t123"],[480,40,40],960,"features.5.0.block.1.1",{}],["t125","act",["t124"],[480,40,40],0,"features.5.0.block.1.2",{"act":"SiLU"}],["t126","mean",["t125"],[480,1,1],0,"features.5.0.block.2.avgpool",{}],["t127","conv",["t126"],[20,1,1],9620,"features.5.0.block.2.fc1",{"c1":480,"c2":20,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t128","act",["t127"],[20,1,1],0,"features.5.0.block.2.activation",{"act":"SiLU"}],["t129","conv",["t128"],[480,1,1],10080,"features.5.0.block.2.fc2",{"c1":20,"c2":480,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t130","act",["t129"],[480,1,1],0,"features.5.0.block.2.scale_activation",{"act":"Sigmoid"}],["t131","mul",["t130","t125"],[480,40,40],0,"",{"name":"mul"}],["t132","conv",["t131"],[112,40,40],53760,"features.5.0.block.3.0",{"c1":480,"c2":112,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t133","bn",["t132"],[112,40,40],224,"features.5.0.block.3.1",{}],["t134","conv",["t133"],[672,40,40],75264,"features.5.1.block.0.0",{"c1":112,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t135","bn",["t134"],[672,40,40],1344,"features.5.1.block.0.1",{}],["t136","act",["t135"],[672,40,40],0,"features.5.1.block.0.2",{"act":"SiLU"}],["t137","conv",["t136"],[672,40,40],16800,"features.5.1.block.1.0",{"c1":672,"c2":672,"k":5,"s":1,"p":2,"g":672,"d":1,"bias":false}],["t138","bn",["t137"],[672,40,40],1344,"features.5.1.block.1.1",{}],["t139","act",["t138"],[672,40,40],0,"features.5.1.block.1.2",{"act":"SiLU"}],["t140","mean",["t139"],[672,1,1],0,"features.5.1.block.2.avgpool",{}],["t141","conv",["t140"],[28,1,1],18844,"features.5.1.block.2.fc1",{"c1":672,"c2":28,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t142","act",["t141"],[28,1,1],0,"features.5.1.block.2.activation",{"act":"SiLU"}],["t143","conv",["t142"],[672,1,1],19488,"features.5.1.block.2.fc2",{"c1":28,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t144","act",["t143"],[672,1,1],0,"features.5.1.block.2.scale_activation",{"act":"Sigmoid"}],["t145","mul",["t144","t139"],[672,40,40],0,"",{"name":"mul"}],["t146","conv",["t145"],[112,40,40],75264,"features.5.1.block.3.0",{"c1":672,"c2":112,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t147","bn",["t146"],[112,40,40],224,"features.5.1.block.3.1",{}],["t149","add",["t147","t133"],[112,40,40],0,"",{"name":"add"}],["t150","conv",["t149"],[672,40,40],75264,"features.5.2.block.0.0",{"c1":112,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t151","bn",["t150"],[672,40,40],1344,"features.5.2.block.0.1",{}],["t152","act",["t151"],[672,40,40],0,"features.5.2.block.0.2",{"act":"SiLU"}],["t153","conv",["t152"],[672,40,40],16800,"features.5.2.block.1.0",{"c1":672,"c2":672,"k":5,"s":1,"p":2,"g":672,"d":1,"bias":false}],["t154","bn",["t153"],[672,40,40],1344,"features.5.2.block.1.1",{}],["t155","act",["t154"],[672,40,40],0,"features.5.2.block.1.2",{"act":"SiLU"}],["t156","mean",["t155"],[672,1,1],0,"features.5.2.block.2.avgpool",{}],["t157","conv",["t156"],[28,1,1],18844,"features.5.2.block.2.fc1",{"c1":672,"c2":28,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t158","act",["t157"],[28,1,1],0,"features.5.2.block.2.activation",{"act":"SiLU"}],["t159","conv",["t158"],[672,1,1],19488,"features.5.2.block.2.fc2",{"c1":28,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t160","act",["t159"],[672,1,1],0,"features.5.2.block.2.scale_activation",{"act":"Sigmoid"}],["t161","mul",["t160","t155"],[672,40,40],0,"",{"name":"mul"}],["t162","conv",["t161"],[112,40,40],75264,"features.5.2.block.3.0",{"c1":672,"c2":112,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t163","bn",["t162"],[112,40,40],224,"features.5.2.block.3.1",{}],["t165","add",["t163","t149"],[112,40,40],0,"",{"name":"add"}],["t166","conv",["t165"],[672,40,40],75264,"features.6.0.block.0.0",{"c1":112,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t167","bn",["t166"],[672,40,40],1344,"features.6.0.block.0.1",{}],["t168","act",["t167"],[672,40,40],0,"features.6.0.block.0.2",{"act":"SiLU"}],["t169","conv",["t168"],[672,20,20],16800,"features.6.0.block.1.0",{"c1":672,"c2":672,"k":5,"s":2,"p":2,"g":672,"d":1,"bias":false}],["t170","bn",["t169"],[672,20,20],1344,"features.6.0.block.1.1",{}],["t171","act",["t170"],[672,20,20],0,"features.6.0.block.1.2",{"act":"SiLU"}],["t172","mean",["t171"],[672,1,1],0,"features.6.0.block.2.avgpool",{}],["t173","conv",["t172"],[28,1,1],18844,"features.6.0.block.2.fc1",{"c1":672,"c2":28,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t174","act",["t173"],[28,1,1],0,"features.6.0.block.2.activation",{"act":"SiLU"}],["t175","conv",["t174"],[672,1,1],19488,"features.6.0.block.2.fc2",{"c1":28,"c2":672,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t176","act",["t175"],[672,1,1],0,"features.6.0.block.2.scale_activation",{"act":"Sigmoid"}],["t177","mul",["t176","t171"],[672,20,20],0,"",{"name":"mul"}],["t178","conv",["t177"],[192,20,20],129024,"features.6.0.block.3.0",{"c1":672,"c2":192,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t179","bn",["t178"],[192,20,20],384,"features.6.0.block.3.1",{}],["t180","conv",["t179"],[1152,20,20],221184,"features.6.1.block.0.0",{"c1":192,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t181","bn",["t180"],[1152,20,20],2304,"features.6.1.block.0.1",{}],["t182","act",["t181"],[1152,20,20],0,"features.6.1.block.0.2",{"act":"SiLU"}],["t183","conv",["t182"],[1152,20,20],28800,"features.6.1.block.1.0",{"c1":1152,"c2":1152,"k":5,"s":1,"p":2,"g":1152,"d":1,"bias":false}],["t184","bn",["t183"],[1152,20,20],2304,"features.6.1.block.1.1",{}],["t185","act",["t184"],[1152,20,20],0,"features.6.1.block.1.2",{"act":"SiLU"}],["t186","mean",["t185"],[1152,1,1],0,"features.6.1.block.2.avgpool",{}],["t187","conv",["t186"],[48,1,1],55344,"features.6.1.block.2.fc1",{"c1":1152,"c2":48,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t188","act",["t187"],[48,1,1],0,"features.6.1.block.2.activation",{"act":"SiLU"}],["t189","conv",["t188"],[1152,1,1],56448,"features.6.1.block.2.fc2",{"c1":48,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t190","act",["t189"],[1152,1,1],0,"features.6.1.block.2.scale_activation",{"act":"Sigmoid"}],["t191","mul",["t190","t185"],[1152,20,20],0,"",{"name":"mul"}],["t192","conv",["t191"],[192,20,20],221184,"features.6.1.block.3.0",{"c1":1152,"c2":192,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t193","bn",["t192"],[192,20,20],384,"features.6.1.block.3.1",{}],["t195","add",["t193","t179"],[192,20,20],0,"",{"name":"add"}],["t196","conv",["t195"],[1152,20,20],221184,"features.6.2.block.0.0",{"c1":192,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t197","bn",["t196"],[1152,20,20],2304,"features.6.2.block.0.1",{}],["t198","act",["t197"],[1152,20,20],0,"features.6.2.block.0.2",{"act":"SiLU"}],["t199","conv",["t198"],[1152,20,20],28800,"features.6.2.block.1.0",{"c1":1152,"c2":1152,"k":5,"s":1,"p":2,"g":1152,"d":1,"bias":false}],["t200","bn",["t199"],[1152,20,20],2304,"features.6.2.block.1.1",{}],["t201","act",["t200"],[1152,20,20],0,"features.6.2.block.1.2",{"act":"SiLU"}],["t202","mean",["t201"],[1152,1,1],0,"features.6.2.block.2.avgpool",{}],["t203","conv",["t202"],[48,1,1],55344,"features.6.2.block.2.fc1",{"c1":1152,"c2":48,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t204","act",["t203"],[48,1,1],0,"features.6.2.block.2.activation",{"act":"SiLU"}],["t205","conv",["t204"],[1152,1,1],56448,"features.6.2.block.2.fc2",{"c1":48,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t206","act",["t205"],[1152,1,1],0,"features.6.2.block.2.scale_activation",{"act":"Sigmoid"}],["t207","mul",["t206","t201"],[1152,20,20],0,"",{"name":"mul"}],["t208","conv",["t207"],[192,20,20],221184,"features.6.2.block.3.0",{"c1":1152,"c2":192,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t209","bn",["t208"],[192,20,20],384,"features.6.2.block.3.1",{}],["t211","add",["t209","t195"],[192,20,20],0,"",{"name":"add"}],["t212","conv",["t211"],[1152,20,20],221184,"features.6.3.block.0.0",{"c1":192,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t213","bn",["t212"],[1152,20,20],2304,"features.6.3.block.0.1",{}],["t214","act",["t213"],[1152,20,20],0,"features.6.3.block.0.2",{"act":"SiLU"}],["t215","conv",["t214"],[1152,20,20],28800,"features.6.3.block.1.0",{"c1":1152,"c2":1152,"k":5,"s":1,"p":2,"g":1152,"d":1,"bias":false}],["t216","bn",["t215"],[1152,20,20],2304,"features.6.3.block.1.1",{}],["t217","act",["t216"],[1152,20,20],0,"features.6.3.block.1.2",{"act":"SiLU"}],["t218","mean",["t217"],[1152,1,1],0,"features.6.3.block.2.avgpool",{}],["t219","conv",["t218"],[48,1,1],55344,"features.6.3.block.2.fc1",{"c1":1152,"c2":48,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t220","act",["t219"],[48,1,1],0,"features.6.3.block.2.activation",{"act":"SiLU"}],["t221","conv",["t220"],[1152,1,1],56448,"features.6.3.block.2.fc2",{"c1":48,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t222","act",["t221"],[1152,1,1],0,"features.6.3.block.2.scale_activation",{"act":"Sigmoid"}],["t223","mul",["t222","t217"],[1152,20,20],0,"",{"name":"mul"}],["t224","conv",["t223"],[192,20,20],221184,"features.6.3.block.3.0",{"c1":1152,"c2":192,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t225","bn",["t224"],[192,20,20],384,"features.6.3.block.3.1",{}],["t227","add",["t225","t211"],[192,20,20],0,"",{"name":"add"}],["t228","conv",["t227"],[1152,20,20],221184,"features.7.0.block.0.0",{"c1":192,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t229","bn",["t228"],[1152,20,20],2304,"features.7.0.block.0.1",{}],["t230","act",["t229"],[1152,20,20],0,"features.7.0.block.0.2",{"act":"SiLU"}],["t231","conv",["t230"],[1152,20,20],10368,"features.7.0.block.1.0",{"c1":1152,"c2":1152,"k":3,"s":1,"p":1,"g":1152,"d":1,"bias":false}],["t232","bn",["t231"],[1152,20,20],2304,"features.7.0.block.1.1",{}],["t233","act",["t232"],[1152,20,20],0,"features.7.0.block.1.2",{"act":"SiLU"}],["t234","mean",["t233"],[1152,1,1],0,"features.7.0.block.2.avgpool",{}],["t235","conv",["t234"],[48,1,1],55344,"features.7.0.block.2.fc1",{"c1":1152,"c2":48,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t236","act",["t235"],[48,1,1],0,"features.7.0.block.2.activation",{"act":"SiLU"}],["t237","conv",["t236"],[1152,1,1],56448,"features.7.0.block.2.fc2",{"c1":48,"c2":1152,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":true}],["t238","act",["t237"],[1152,1,1],0,"features.7.0.block.2.scale_activation",{"act":"Sigmoid"}],["t239","mul",["t238","t233"],[1152,20,20],0,"",{"name":"mul"}],["t240","conv",["t239"],[320,20,20],368640,"features.7.0.block.3.0",{"c1":1152,"c2":320,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t241","bn",["t240"],[320,20,20],640,"features.7.0.block.3.1",{}],["t242","conv",["t241"],[1280,20,20],409600,"features.8.0",{"c1":320,"c2":1280,"k":1,"s":1,"p":0,"g":1,"d":1,"bias":false}],["t243","bn",["t242"],[1280,20,20],2560,"features.8.1",{}],["t244","act",["t243"],[1280,20,20],0,"features.8.2",{"act":"SiLU"}]] },
  { kind: 'torchvision', name: 'convnext_tiny', label: 'ConvNeXt-Tiny', input: 640, preset: true, outputs: [[0, 'features.0', 96, 4, 4896, 127795200, 't1'], [1, 'features.1', 96, 4, 242784, 6180864000, 't34'], [2, 'features.2', 192, 8, 316896, 6662553600, 't36'], [3, 'features.3', 192, 8, 1235040, 12520243200, 't69'], [4, 'features.4', 384, 16, 1530720, 12997017600, 't71'], [5, 'features.5', 384, 16, 12348000, 30277017600, 't170'], [6, 'features.6', 768, 32, 13529184, 30751334400, 't172'], [7, 'features.7', 768, 32, 27818592, 36462489600, 't205']], graph: [["t0","conv",["in"],[96,160,160],4704,"features.0.0",{"c1":3,"c2":96,"k":4,"s":4,"p":0,"g":1,"d":1,"bias":true}],["t1","ln",["t0"],[96,160,160],192,"features.0.1",{}],["t2","weight",[],[1,1],96,"features.1.0.layer_scale",{}],["t3","conv",["t1"],[96,160,160],4800,"features.1.0.block.0",{"c1":96,"c2":96,"k":7,"s":1,"p":3,"g":96,"d":1,"bias":true}],["t5","ln",["t3"],[96,160,160],192,"features.1.0.block.2",{}],["t6","linear",["t5"],[384,160,160],37248,"features.1.0.block.3",{"c1":96,"c2":384,"bias":true}],["t7","act",["t6"],[384,160,160],0,"features.1.0.block.4",{"act":"GELU"}],["t8","linear",["t7"],[96,160,160],36960,"features.1.0.block.5",{"c1":384,"c2":96,"bias":true}],["t10","mul",["t2","t8"],[96,160,160],0,"",{"name":"mul"}],["t12","add",["t10","t1"],[96,160,160],0,"",{"name":"add"}],["t13","weight",[],[1,1],96,"features.1.1.layer_scale",{}],["t14","conv",["t12"],[96,160,160],4800,"features.1.1.block.0",{"c1":96,"c2":96,"k":7,"s":1,"p":3,"g":96,"d":1,"bias":true}],["t16","ln",["t14"],[96,160,160],192,"features.1.1.block.2",{}],["t17","linear",["t16"],[384,160,160],37248,"features.1.1.block.3",{"c1":96,"c2":384,"bias":true}],["t18","act",["t17"],[384,160,160],0,"features.1.1.block.4",{"act":"GELU"}],["t19","linear",["t18"],[96,160,160],36960,"features.1.1.block.5",{"c1":384,"c2":96,"bias":true}],["t21","mul",["t13","t19"],[96,160,160],0,"",{"name":"mul"}],["t23","add",["t21","t12"],[96,160,160],0,"",{"name":"add"}],["t24","weight",[],[1,1],96,"features.1.2.layer_scale",{}],["t25","conv",["t23"],[96,160,160],4800,"features.1.2.block.0",{"c1":96,"c2":96,"k":7,"s":1,"p":3,"g":96,"d":1,"bias":true}],["t27","ln",["t25"],[96,160,160],192,"features.1.2.block.2",{}],["t28","linear",["t27"],[384,160,160],37248,"features.1.2.block.3",{"c1":96,"c2":384,"bias":true}],["t29","act",["t28"],[384,160,160],0,"features.1.2.block.4",{"act":"GELU"}],["t30","linear",["t29"],[96,160,160],36960,"features.1.2.block.5",{"c1":384,"c2":96,"bias":true}],["t32","mul",["t24","t30"],[96,160,160],0,"",{"name":"mul"}],["t34","add",["t32","t23"],[96,160,160],0,"",{"name":"add"}],["t35","ln",["t34"],[96,160,160],192,"features.2.0",{}],["t36","conv",["t35"],[192,80,80],73920,"features.2.1",{"c1":96,"c2":192,"k":2,"s":2,"p":0,"g":1,"d":1,"bias":true}],["t37","weight",[],[1,1],192,"features.3.0.layer_scale",{}],["t38","conv",["t36"],[192,80,80],9600,"features.3.0.block.0",{"c1":192,"c2":192,"k":7,"s":1,"p":3,"g":192,"d":1,"bias":true}],["t40","ln",["t38"],[192,80,80],384,"features.3.0.block.2",{}],["t41","linear",["t40"],[768,80,80],148224,"features.3.0.block.3",{"c1":192,"c2":768,"bias":true}],["t42","act",["t41"],[768,80,80],0,"features.3.0.block.4",{"act":"GELU"}],["t43","linear",["t42"],[192,80,80],147648,"features.3.0.block.5",{"c1":768,"c2":192,"bias":true}],["t45","mul",["t37","t43"],[192,80,80],0,"",{"name":"mul"}],["t47","add",["t45","t36"],[192,80,80],0,"",{"name":"add"}],["t48","weight",[],[1,1],192,"features.3.1.layer_scale",{}],["t49","conv",["t47"],[192,80,80],9600,"features.3.1.block.0",{"c1":192,"c2":192,"k":7,"s":1,"p":3,"g":192,"d":1,"bias":true}],["t51","ln",["t49"],[192,80,80],384,"features.3.1.block.2",{}],["t52","linear",["t51"],[768,80,80],148224,"features.3.1.block.3",{"c1":192,"c2":768,"bias":true}],["t53","act",["t52"],[768,80,80],0,"features.3.1.block.4",{"act":"GELU"}],["t54","linear",["t53"],[192,80,80],147648,"features.3.1.block.5",{"c1":768,"c2":192,"bias":true}],["t56","mul",["t48","t54"],[192,80,80],0,"",{"name":"mul"}],["t58","add",["t56","t47"],[192,80,80],0,"",{"name":"add"}],["t59","weight",[],[1,1],192,"features.3.2.layer_scale",{}],["t60","conv",["t58"],[192,80,80],9600,"features.3.2.block.0",{"c1":192,"c2":192,"k":7,"s":1,"p":3,"g":192,"d":1,"bias":true}],["t62","ln",["t60"],[192,80,80],384,"features.3.2.block.2",{}],["t63","linear",["t62"],[768,80,80],148224,"features.3.2.block.3",{"c1":192,"c2":768,"bias":true}],["t64","act",["t63"],[768,80,80],0,"features.3.2.block.4",{"act":"GELU"}],["t65","linear",["t64"],[192,80,80],147648,"features.3.2.block.5",{"c1":768,"c2":192,"bias":true}],["t67","mul",["t59","t65"],[192,80,80],0,"",{"name":"mul"}],["t69","add",["t67","t58"],[192,80,80],0,"",{"name":"add"}],["t70","ln",["t69"],[192,80,80],384,"features.4.0",{}],["t71","conv",["t70"],[384,40,40],295296,"features.4.1",{"c1":192,"c2":384,"k":2,"s":2,"p":0,"g":1,"d":1,"bias":true}],["t72","weight",[],[1,1],384,"features.5.0.layer_scale",{}],["t73","conv",["t71"],[384,40,40],19200,"features.5.0.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t75","ln",["t73"],[384,40,40],768,"features.5.0.block.2",{}],["t76","linear",["t75"],[1536,40,40],591360,"features.5.0.block.3",{"c1":384,"c2":1536,"bias":true}],["t77","act",["t76"],[1536,40,40],0,"features.5.0.block.4",{"act":"GELU"}],["t78","linear",["t77"],[384,40,40],590208,"features.5.0.block.5",{"c1":1536,"c2":384,"bias":true}],["t80","mul",["t72","t78"],[384,40,40],0,"",{"name":"mul"}],["t82","add",["t80","t71"],[384,40,40],0,"",{"name":"add"}],["t83","weight",[],[1,1],384,"features.5.1.layer_scale",{}],["t84","conv",["t82"],[384,40,40],19200,"features.5.1.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t86","ln",["t84"],[384,40,40],768,"features.5.1.block.2",{}],["t87","linear",["t86"],[1536,40,40],591360,"features.5.1.block.3",{"c1":384,"c2":1536,"bias":true}],["t88","act",["t87"],[1536,40,40],0,"features.5.1.block.4",{"act":"GELU"}],["t89","linear",["t88"],[384,40,40],590208,"features.5.1.block.5",{"c1":1536,"c2":384,"bias":true}],["t91","mul",["t83","t89"],[384,40,40],0,"",{"name":"mul"}],["t93","add",["t91","t82"],[384,40,40],0,"",{"name":"add"}],["t94","weight",[],[1,1],384,"features.5.2.layer_scale",{}],["t95","conv",["t93"],[384,40,40],19200,"features.5.2.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t97","ln",["t95"],[384,40,40],768,"features.5.2.block.2",{}],["t98","linear",["t97"],[1536,40,40],591360,"features.5.2.block.3",{"c1":384,"c2":1536,"bias":true}],["t99","act",["t98"],[1536,40,40],0,"features.5.2.block.4",{"act":"GELU"}],["t100","linear",["t99"],[384,40,40],590208,"features.5.2.block.5",{"c1":1536,"c2":384,"bias":true}],["t102","mul",["t94","t100"],[384,40,40],0,"",{"name":"mul"}],["t104","add",["t102","t93"],[384,40,40],0,"",{"name":"add"}],["t105","weight",[],[1,1],384,"features.5.3.layer_scale",{}],["t106","conv",["t104"],[384,40,40],19200,"features.5.3.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t108","ln",["t106"],[384,40,40],768,"features.5.3.block.2",{}],["t109","linear",["t108"],[1536,40,40],591360,"features.5.3.block.3",{"c1":384,"c2":1536,"bias":true}],["t110","act",["t109"],[1536,40,40],0,"features.5.3.block.4",{"act":"GELU"}],["t111","linear",["t110"],[384,40,40],590208,"features.5.3.block.5",{"c1":1536,"c2":384,"bias":true}],["t113","mul",["t105","t111"],[384,40,40],0,"",{"name":"mul"}],["t115","add",["t113","t104"],[384,40,40],0,"",{"name":"add"}],["t116","weight",[],[1,1],384,"features.5.4.layer_scale",{}],["t117","conv",["t115"],[384,40,40],19200,"features.5.4.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t119","ln",["t117"],[384,40,40],768,"features.5.4.block.2",{}],["t120","linear",["t119"],[1536,40,40],591360,"features.5.4.block.3",{"c1":384,"c2":1536,"bias":true}],["t121","act",["t120"],[1536,40,40],0,"features.5.4.block.4",{"act":"GELU"}],["t122","linear",["t121"],[384,40,40],590208,"features.5.4.block.5",{"c1":1536,"c2":384,"bias":true}],["t124","mul",["t116","t122"],[384,40,40],0,"",{"name":"mul"}],["t126","add",["t124","t115"],[384,40,40],0,"",{"name":"add"}],["t127","weight",[],[1,1],384,"features.5.5.layer_scale",{}],["t128","conv",["t126"],[384,40,40],19200,"features.5.5.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t130","ln",["t128"],[384,40,40],768,"features.5.5.block.2",{}],["t131","linear",["t130"],[1536,40,40],591360,"features.5.5.block.3",{"c1":384,"c2":1536,"bias":true}],["t132","act",["t131"],[1536,40,40],0,"features.5.5.block.4",{"act":"GELU"}],["t133","linear",["t132"],[384,40,40],590208,"features.5.5.block.5",{"c1":1536,"c2":384,"bias":true}],["t135","mul",["t127","t133"],[384,40,40],0,"",{"name":"mul"}],["t137","add",["t135","t126"],[384,40,40],0,"",{"name":"add"}],["t138","weight",[],[1,1],384,"features.5.6.layer_scale",{}],["t139","conv",["t137"],[384,40,40],19200,"features.5.6.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t141","ln",["t139"],[384,40,40],768,"features.5.6.block.2",{}],["t142","linear",["t141"],[1536,40,40],591360,"features.5.6.block.3",{"c1":384,"c2":1536,"bias":true}],["t143","act",["t142"],[1536,40,40],0,"features.5.6.block.4",{"act":"GELU"}],["t144","linear",["t143"],[384,40,40],590208,"features.5.6.block.5",{"c1":1536,"c2":384,"bias":true}],["t146","mul",["t138","t144"],[384,40,40],0,"",{"name":"mul"}],["t148","add",["t146","t137"],[384,40,40],0,"",{"name":"add"}],["t149","weight",[],[1,1],384,"features.5.7.layer_scale",{}],["t150","conv",["t148"],[384,40,40],19200,"features.5.7.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t152","ln",["t150"],[384,40,40],768,"features.5.7.block.2",{}],["t153","linear",["t152"],[1536,40,40],591360,"features.5.7.block.3",{"c1":384,"c2":1536,"bias":true}],["t154","act",["t153"],[1536,40,40],0,"features.5.7.block.4",{"act":"GELU"}],["t155","linear",["t154"],[384,40,40],590208,"features.5.7.block.5",{"c1":1536,"c2":384,"bias":true}],["t157","mul",["t149","t155"],[384,40,40],0,"",{"name":"mul"}],["t159","add",["t157","t148"],[384,40,40],0,"",{"name":"add"}],["t160","weight",[],[1,1],384,"features.5.8.layer_scale",{}],["t161","conv",["t159"],[384,40,40],19200,"features.5.8.block.0",{"c1":384,"c2":384,"k":7,"s":1,"p":3,"g":384,"d":1,"bias":true}],["t163","ln",["t161"],[384,40,40],768,"features.5.8.block.2",{}],["t164","linear",["t163"],[1536,40,40],591360,"features.5.8.block.3",{"c1":384,"c2":1536,"bias":true}],["t165","act",["t164"],[1536,40,40],0,"features.5.8.block.4",{"act":"GELU"}],["t166","linear",["t165"],[384,40,40],590208,"features.5.8.block.5",{"c1":1536,"c2":384,"bias":true}],["t168","mul",["t160","t166"],[384,40,40],0,"",{"name":"mul"}],["t170","add",["t168","t159"],[384,40,40],0,"",{"name":"add"}],["t171","ln",["t170"],[384,40,40],768,"features.6.0",{}],["t172","conv",["t171"],[768,20,20],1180416,"features.6.1",{"c1":384,"c2":768,"k":2,"s":2,"p":0,"g":1,"d":1,"bias":true}],["t173","weight",[],[1,1],768,"features.7.0.layer_scale",{}],["t174","conv",["t172"],[768,20,20],38400,"features.7.0.block.0",{"c1":768,"c2":768,"k":7,"s":1,"p":3,"g":768,"d":1,"bias":true}],["t176","ln",["t174"],[768,20,20],1536,"features.7.0.block.2",{}],["t177","linear",["t176"],[3072,20,20],2362368,"features.7.0.block.3",{"c1":768,"c2":3072,"bias":true}],["t178","act",["t177"],[3072,20,20],0,"features.7.0.block.4",{"act":"GELU"}],["t179","linear",["t178"],[768,20,20],2360064,"features.7.0.block.5",{"c1":3072,"c2":768,"bias":true}],["t181","mul",["t173","t179"],[768,20,20],0,"",{"name":"mul"}],["t183","add",["t181","t172"],[768,20,20],0,"",{"name":"add"}],["t184","weight",[],[1,1],768,"features.7.1.layer_scale",{}],["t185","conv",["t183"],[768,20,20],38400,"features.7.1.block.0",{"c1":768,"c2":768,"k":7,"s":1,"p":3,"g":768,"d":1,"bias":true}],["t187","ln",["t185"],[768,20,20],1536,"features.7.1.block.2",{}],["t188","linear",["t187"],[3072,20,20],2362368,"features.7.1.block.3",{"c1":768,"c2":3072,"bias":true}],["t189","act",["t188"],[3072,20,20],0,"features.7.1.block.4",{"act":"GELU"}],["t190","linear",["t189"],[768,20,20],2360064,"features.7.1.block.5",{"c1":3072,"c2":768,"bias":true}],["t192","mul",["t184","t190"],[768,20,20],0,"",{"name":"mul"}],["t194","add",["t192","t183"],[768,20,20],0,"",{"name":"add"}],["t195","weight",[],[1,1],768,"features.7.2.layer_scale",{}],["t196","conv",["t194"],[768,20,20],38400,"features.7.2.block.0",{"c1":768,"c2":768,"k":7,"s":1,"p":3,"g":768,"d":1,"bias":true}],["t198","ln",["t196"],[768,20,20],1536,"features.7.2.block.2",{}],["t199","linear",["t198"],[3072,20,20],2362368,"features.7.2.block.3",{"c1":768,"c2":3072,"bias":true}],["t200","act",["t199"],[3072,20,20],0,"features.7.2.block.4",{"act":"GELU"}],["t201","linear",["t200"],[768,20,20],2360064,"features.7.2.block.5",{"c1":3072,"c2":768,"bias":true}],["t203","mul",["t195","t201"],[768,20,20],0,"",{"name":"mul"}],["t205","add",["t203","t194"],[768,20,20],0,"",{"name":"add"}]] }
].forEach(defineBackbone);
/* The backbone that a Backbone block names, and the outputs it taps, deepest last in cost. */
function backboneOf(args) {
  const [kind, name, ...taps] = args, b = BACKBONES[backboneKey(kind, name)];
  if (!BACKBONE_KINDS[kind] || typeof name !== 'string') throw new Error('a Backbone block needs a kind (torchvision, timm or file), a name, and the numbers of its outputs');
  if (!b) throw new Error(`the backbone ${name} is not loaded. Add its backbone.json under Model, Replace backbone`);
  if (!taps.length) throw new Error('the Backbone block taps no output. Add the number of at least one output');
  const outs = taps.map(t => { const o = b.outputs.find(x => x.tap === t); if (!o) throw new Error(`${b.label} has no output ${JSON.stringify(t)}. It has ${b.outputs.map(x => x.tap).join(', ')}`); return o; });
  return { b, outs, deep: outs.reduce((x, o) => o.params > x.params || (o.params === x.params && o.tap > x.tap) ? o : x) };
}
const mapSize = (imgsz, stride) => Math.ceil(imgsz / stride);

/* ---------- Blocks measured in Ultralytics ----------
   Blocks and heads that YOLOscope has no formulas for, such as RepNCSPELAN4 of YOLOv9, PSA of YOLOv10, the RT-DETR
   decoder, or the Segment, Pose, OBB and Classify heads. The Python helper builds the model in Ultralytics and measures
   each of them in PyTorch: inputs, output, parameters, cost and the layers inside. The measurement holds for the inputs,
   arguments and scale it was made with; when any of them changes, the block asks to be measured again. */
const MEASURED = {};
const isHead = n => n.module === 'Detect' || !!M[n.module]?.head;
function measuredModule(name, head) {
  if (M[name] && !M[name].measured) return M[name];
  const d = M[name] ||= { cat: 'ultra', kind: 'measured', measured: true, hidden: true, free: true, args: [], need: 0, rf: () => [NaN, 1] };
  if (head) { d.head = true; d.cat = 'detect'; }
  d.about = d.head ? `The ${name} head of Ultralytics. YOLOscope has no formulas for it, so the Python helper measured it in PyTorch` : `An Ultralytics block that YOLOscope has no formulas for. The Python helper measured it in PyTorch`;
  return d;
}
const measureSig = (g, n) => JSON.stringify([n.module, n.args, n.repeats, g.scales[g.scale], M[n.module]?.head ? g.nc : 0, n.from.length]);
const isShape = s => Array.isArray(s) && s.length === 3 && s.every(v => isInt(v) && v > 0);
const firstShape = s => { if (!Array.isArray(s)) return null; if (s.length && s.every(v => typeof v === 'number')) return s; for (const q of s) { const f = firstShape(q); if (f) return f; } return null; };
const channelsOf = s => isShape(s) ? s[0] : Array.isArray(s) ? s.map(channelsOf) : null;
let measureCount = 0;
function defineMeasured(e) {
  if (!e || typeof e !== 'object' || typeof e.key !== 'string' || !/^u\d+-[\w.]+$/.test(e.key) || typeof e.type !== 'string' || !/^[\w.]{1,60}$/.test(e.type)) throw new Error('a measured block is damaged');
  if (!isInt(e.params) || e.params < 0 || !(e.macs === null || (Number.isFinite(e.macs) && e.macs >= 0)) || !isInt(e.imgsz) || e.imgsz < 32 || !(e.inStride > 0) || !Array.isArray(e.ins)) throw new Error('a measured block is damaged');
  const kinds = [e.out, e.maps, e.vector].filter(Boolean).length; if (kinds !== 1) throw new Error('a measured block is damaged');
  if (e.out && !(isInt(e.out[0]) && e.out[0] > 0 && e.out[1] > 0)) throw new Error('a measured block is damaged');
  if (e.maps && !e.maps.every(m => isInt(m[0]) && m[0] > 0 && m[1] > 0)) throw new Error('a measured block is damaged');
  if (e.vector && !(Array.isArray(e.vector) && e.vector.every(v => isInt(v) && v > 0))) throw new Error('a measured block is damaged');
  let graph = null, ends = null;
  if (Array.isArray(e.graph) && e.graph.length && Array.isArray(e.ends) && e.ends.length) {
    if (e.graph.length > 6000) throw new Error('a measured block has too many traced steps');
    const p = parseGraph(e.graph); if (e.ends.every(x => p.seen.has(x) && x !== 'in')) { graph = p.graph; ends = e.ends.slice(); }
  }
  measuredModule(e.type, !!e.head); measureCount = Math.max(measureCount, +e.key.slice(1, e.key.indexOf('-')) + 1);
  const keep = { key: e.key, type: e.type, head: !!e.head, sig: String(e.sig), ins: e.ins, inStride: e.inStride, params: e.params, macs: e.macs, imgsz: e.imgsz, anchors: e.anchors || 0, why: typeof e.why === 'string' ? e.why.slice(0, 200) : '',
    ...(e.out ? { out: e.out.slice(0, 2) } : e.maps ? { maps: e.maps.map(m => m.slice(0, 2)) } : { vector: e.vector.slice() }), ...(graph ? { graph: e.graph, ends } : {}) };
  MEASURED[e.key] = { ...keep, b: graph ? { kind: 'ultra', name: e.type, label: e.type, input: e.imgsz, outputs: [], graph } : null };
  return MEASURED[e.key];
}
/* One row of the helper's measurement (bench_worker.py measure) as a measured block. */
function measuredFrom(g, n, L, imgsz, head) {
  const first = firstShape(L.ins); if (!first || first.length !== 3) throw new Error(`block ${L.i} (${L.type}) reads no map, so it cannot be measured`);
  const e = { key: `u${measureCount++}-${n.module}`, type: n.module, head, ins: isShape(L.ins) ? [L.ins[0]] : L.ins.slice(0, n.from.length).map(channelsOf), inStride: imgsz / first[1], params: L.params, macs: L.macs ?? null, imgsz, graph: L.graph, ends: L.ends, why: L.why };
  if (!head && isShape(L.out)) e.out = [L.out[0], imgsz / L.out[1]];
  else if (!head && Array.isArray(L.out) && L.out.length && L.out.every(isShape)) e.maps = L.out.map(s => [s[0], imgsz / s[1]]);
  else { const v = firstShape(L.out); if (!v) throw new Error(`block ${L.i} (${L.type}) gives no tensor`); e.vector = v.slice(); }
  if (head) e.anchors = (isShape(L.ins) ? [L.ins] : L.ins.filter(isShape)).reduce((t, s) => t + s[1] * s[2], 0);
  n.meas = e.key; measuredModule(n.module, head); e.sig = measureSig(g, n);
  return defineMeasured(e);
}
/* Every measured block of g, measured again from the helper's answer for g's own YAML. */
function applyMeasure(g0, r) {
  const g = clone(g0); if (!r || !Array.isArray(r.layers) || r.layers.length !== g.nodes.length) throw new Error(`Ultralytics built ${r?.layers?.length ?? 0} blocks, but the graph has ${g.nodes.length}`);
  g.nodes.forEach((n, i) => { if (M[n.module].measured) measuredFrom(g, n, r.layers[i], r.imgsz || 640, i === g.nodes.length - 1 && !!M[n.module].head); });
  if (r.task) g.task = String(r.task); return g;
}
const usedMeasured = g => [...new Set(g.nodes.map(n => n.meas).filter(k => MEASURED[k]))].map(k => { const { b, ...e } = MEASURED[k]; return e; });
/* For each stride, the outputs with that stride. The last one is the usual choice: it is the end of its stage. */
const backboneStrides = b => { const m = {}; b.outputs.forEach(o => { if (isInt(o.stride)) (m[o.stride] ||= []).push(o); }); return m; };
const customBackbones = () => Object.values(BACKBONES).filter(b => !b.preset).map(b => ({ schema: 'bench-backbone', version: 1, ...b, ...(b.graph ? { graph: b.graph.map(x => [x.id, x.kind, x.from, x.out, x.params, x.layer, Object.fromEntries(['c1', 'c2', 'k', 's', 'p', 'g', 'd', 'bias', 'act', 'name'].filter(k => x[k] !== undefined && x[k] !== '' && x[k] !== false).map(k => [k, x[k]]))]) } : {}) }));
/* The receptive field and the step size of every traced step, in input pixels. A global average sees the whole image. */
function backboneFields(b) {
  if (!b.graph) return null; if (b.fields) return b.fields; const rf = { in: 1 }, jump = { in: 1 };
  for (const x of b.graph) { const f = x.from.length ? x.from : ['in'], r = Math.max(...f.map(q => rf[q])), j = jump[f[0]];
    if ((x.kind === 'conv' || x.kind === 'maxpool' || x.kind === 'avgpool') && x.k) { rf[x.id] = r + (x.k - 1) * (x.d || 1) * j; jump[x.id] = j * (x.s || 1); }
    else if (x.kind === 'mean' && x.out && x.out[1] === 1) { rf[x.id] = Infinity; jump[x.id] = j; }
    else { rf[x.id] = x.kind === 'weight' ? 0 : r; jump[x.id] = j; } }
  const local = { in: 1 };  /* the same without global averages: what the convolutions alone can see */
  for (const x of b.graph) { const f = x.from.length ? x.from : ['in'], r = Math.max(...f.map(q => local[q]));
    local[x.id] = x.kind === 'mean' && x.out && x.out[1] === 1 ? -Infinity : (x.kind === 'conv' || x.kind === 'maxpool' || x.kind === 'avgpool') && x.k ? r + (x.k - 1) * (x.d || 1) * jump[f[0]] : x.kind === 'weight' ? -Infinity : r; }
  return b.fields = { rf, jump, local };
}
const usedBackbones = g => [...new Set(g.nodes.filter(n => n.module === 'Backbone').map(n => backboneKey(n.args[0], n.args[1])))].map(k => BACKBONES[k]).filter(Boolean);
/* The blocks after the last stage that keep its size, such as SPPF. They stay when the backbone is replaced. */
const TAIL = ['SPPF', 'C2PSA', 'SEAttn', 'ECAAttn', 'CBAMAttn', 'CoordAttn'];
function backboneTail(g) {
  const bb = g.nodes.filter(n => n.section === 'backbone'), tail = [];
  for (let i = bb.length - 1; i > 0; i--) { const n = bb[i]; if (!(TAIL.includes(n.module) || M[n.module].own) || n.from.length !== 1 || n.from[0] !== bb[i - 1].id) break; tail.unshift(n.id); }
  return tail;
}
/* What a replacement needs: the strides that the neck, the head and the kept tail read from the old backbone. */
function backbonePlan(g, ev = evaluate(g)) {
  const bb = g.nodes.filter(n => n.section === 'backbone'), tail = new Set(backboneTail(g)), gone = new Set(bb.filter(n => !tail.has(n.id)).map(n => n.id));
  if (!gone.size) throw new Error('this network has no backbone blocks to replace');
  const reads = new Map(); for (const n of g.nodes) if (!gone.has(n.id)) n.from.forEach(f => { if (gone.has(f)) { const s = ev.nodes[f]?.stride; if (!isInt(s)) throw new Error(`block ${at(g, n.id)} reads block ${at(g, f)}, whose stride is not known. Fix the network first`); reads.set(f, s); } });
  if (!reads.size) throw new Error('nothing after the backbone reads it');
  return { gone, tail: [...tail], reads, strides: [...new Set(reads.values())].sort((a, b) => a - b) };
}
/* Replaces the backbone by an outside CNN. The neck, the head and blocks such as SPPF stay and are connected to the
   outputs with the same strides. choice: { stride: output number }, by default the last output of each stride. */
function replaceBackbone(g0, key, choice = {}, ev = evaluate(g0)) {
  const b = BACKBONES[key]; if (!b) throw new Error('that backbone is not loaded');
  const g = clone(g0), plan = backbonePlan(g, ev), by = backboneStrides(b), taps = plan.strides.map(s => { const list = by[s]; if (!list) throw new Error(`${b.label} gives no map at stride ${s}, which this neck reads. It has strides ${Object.keys(by).join(', ')}`); const t = choice[s] ?? list[list.length - 1].tap, o = list.find(x => x.tap === +t); if (!o) throw new Error(`output ${t} of ${b.label} does not have stride ${s}`); return o; });
  const body = { id: newId(g), module: 'Backbone', args: [b.kind, b.name, ...taps.map(o => o.tap)], repeats: 1, from: [INPUT], section: 'backbone', note: b.label };
  const picks = taps.map((o, k) => ({ id: newId(g), module: 'Pick', args: [o.c, k], repeats: 1, from: [body.id], section: 'backbone', note: `P${Math.log2(o.stride)} of ${b.label}, ${o.layer}` }));
  const pickOf = Object.fromEntries(plan.strides.map((s, k) => [s, picks[k].id]));
  g.nodes = [body, ...picks, ...g.nodes.filter(n => !plan.gone.has(n.id)).map(n => ({ ...n, from: n.from.map(f => plan.gone.has(f) ? pickOf[plan.reads.get(f)] : f) }))];
  const old = usedBackbones(g0)[0]; g.name = `${old ? g0.name.replace(` + ${old.label}`, '') : g0.name} + ${b.label}`.slice(0, 80);
  return { graph: g, ids: [body.id] };
}

/* The same formula as Python, for register.py. Channels come as c[0], c[1]; arguments as a[0], a[1]. */
const outPython = t => t.replace(/\^/g, '**').replace(/[a-z]+\d*/gi, k => k === 'c' ? 'c[0]' : k === 's' ? 'len(c)' : /^[ca]\d$/.test(k) ? `${k[0]}[${k[1] - 1}]` : k);
const ownModules = g => Object.fromEntries(g.nodes.filter(n => M[n.module]?.own).map(n => [n.module, M[n.module].own]));
const usesBench = g => g.nodes.some(n => M[n.module]?.bench);

/* ---------- 5. Graph helpers ---------- */
const clone = g => JSON.parse(JSON.stringify(g));
const at = (g, id) => { const i = g.nodes.findIndex(n => n.id === id); if (i < 0) throw new Error('that block no longer exists'); return i; };
const consumers = (g, id) => g.nodes.filter(n => n.from.includes(id));
const scaleOf = g => g.scales[g.scale];
const scaleChannels = (g, c) => { const [, w, mx] = scaleOf(g); return divisible(Math.min(c, mx) * w); };
/* A YAML channel value that scales to exactly c, or the closest one. */
const unscale = (g, c) => { const w = scaleOf(g)[1], v = Math.round(c / w); for (const x of [v, v - 1, v + 1, Math.floor(c / w)]) if (x > 0 && scaleChannels(g, x) === c) return x; return Math.max(1, v); };
const scaledRepeats = (g, n) => n > 1 ? Math.max(pyRound(n * scaleOf(g)[0]), 1) : n;
const newId = g => 'n' + g.next++;
const sectionName = n => n.module === 'Detect' || M[n.module]?.head ? 'head' : n.section;

function readArgs(def, raw) {
  if (def.free) return { list: raw };
  if (raw.length > def.args.length) throw new Error(`too many arguments: ${raw.length} given, at most ${def.args.length} supported`);
  if (raw.length < (def.need ?? 1)) throw new Error(`too few arguments: at least ${def.need ?? 1} needed`);
  const a = {};
  def.args.forEach((s, i) => {
    const v = i < raw.length ? raw[i] : s.def, bad = w => { throw new Error(`${s.label} must be ${w}, not ${JSON.stringify(v)}`); };
    if (s.key === 'area' && v === -1 && a.a2 === false) { a[s.key] = v; return; } /* stock YOLO12 writes -1 where area attention is off */
    if (s.type === 'int' && !(isInt(v) && v >= (s.key === 'p' ? 0 : 1))) bad('a whole number above 0');
    if (s.type === 'intnull' && v !== null && !(isInt(v) && v >= 0)) bad('blank or a whole number');
    if (s.type === 'float' && !(typeof v === 'number' && v > 0 && v <= 16)) bad('a number above 0');
    if (s.type === 'bool' && typeof v !== 'boolean' && !(s.key === 'act')) { if (v === 0 || v === 1) { a[s.key] = !!v; return; } bad('on or off'); }
    if (s.type === 'mode' && !['nearest', 'bilinear', 'bicubic'].includes(v)) bad('nearest, bilinear or bicubic');
    if (s.type === 'pattern' && !PATTERNS.includes(v)) bad('window, channel or conv');
    if (s.type === 'one' && v !== 1) bad('1 (join channels)');
    a[s.key] = v;
  });
  return a;
}

/* ---------- 6. Evaluation ---------- */
function detectCost(chs, sizes, nc, reg, legacy, e2e) {
  const C = new Cost(), one = new Cost(), c2 = Math.max(16, Math.floor(chs[0] / 4), reg * 4), c3 = Math.max(chs[0], Math.min(nc, 100));
  let anchors = 0; const perLevel = [];
  chs.forEach((x, i) => {
    const [h, w] = sizes[i], before = one.p; anchors += h * w;
    one.conv(x, c2, 3, 1, h, w); one.conv(c2, c2, 3, 1, h, w); one.conv(c2, 4 * reg, 1, 1, h, w, { bn: false, bias: true });
    if (legacy) { one.conv(x, c3, 3, 1, h, w); one.conv(c3, c3, 3, 1, h, w); }
    else { one.conv(x, x, 3, 1, h, w, { g: x }); one.conv(x, c3, 1, 1, h, w); one.conv(c3, c3, 3, 1, h, w, { g: c3 }); one.conv(c3, c3, 1, 1, h, w); }
    one.conv(c3, nc, 1, 1, h, w, { bn: false, bias: true });
    perLevel.push(one.p - before);
  });
  C.add(one, e2e ? 2 : 1, 1);
  if (reg > 1) { const m = reg * 4 * anchors; C.p += reg; C.fp += reg; C.m += m; C.fm += m; }
  return { C, anchors, perLevel, boxWidth: c2, clsWidth: c3 };
}
/* Ultralytics finds the strides by running every new model once at 256 x 256, so a design must fit there too. */
const BUILD = 256;
function evaluate(g, imgsz = 640) {
  const res = evaluateAt(g, imgsz); if (!res.ok || imgsz === BUILD) return res;
  const b = evaluateAt(g, BUILD); if (b.ok) { res.strides = b.strides; return res; }
  for (const id of b.order) for (const e of b.nodes[id].errors) { res.nodes[id].errors.push(`fits at ${imgsz}, but Ultralytics builds every model at ${BUILD} x ${BUILD} first, and there: ${e}`); res.errors++; }
  res.ok = false; return res;
}
/* Cells compared by attention: the largest group of cells and the number of pairs in one pass. */
function tokenPairs(m, r) {
  const a = r.args || {}, [, h, w] = r.out, N = h * w;
  if (m === 'C2PSA' || (m === 'C3k2' && a.attn)) return { cells: N, pairs: N * N }; if (m === 'A2C2f' && a.a2) return { cells: N / a.area, pairs: N * N / a.area };
  if (M[m].graph) { const q = Math.floor(h / a.pool) * Math.floor(w / a.pool); return { cells: q, pairs: q * q }; }
  if (m === 'NeckFusion' && a.pattern === 'window') { const n = Math.ceil(h / a.window) * Math.ceil(w / a.window); return { cells: a.window ** 2, pairs: n * a.window ** 4 }; } return null;
}
function evaluateAt(g, imgsz) {
  const R = {}, index = {}, res = { nodes: R, imgsz, params: 0, fusedParams: 0, gflops: 0, fusedGflops: 0, attnGflops: 0, strides: [], errors: 0, order: [] };
  let legacy = true;
  const inp = { out: [3, imgsz, imgsz], stride: 1, rf: 1, jump: 1 };
  const get = id => id === INPUT ? inp : R[id];
  const label = id => id === INPUT ? 'the image' : `block ${index[id]}`;
  g.nodes.forEach((n, i) => {
    index[n.id] = i;
    const def = M[n.module], r = R[n.id] = { i, inputs: [], out: null, stride: null, rf: null, jump: null, params: 0, fusedParams: 0, gflops: 0, fusedGflops: 0, attnGflops: 0, repeats: 1, errors: [], blocked: false };
    res.order.push(n.id);
    const src = n.from.map(get);
    if (src.some(s => !s)) { r.errors.push('an input comes from a later block, which would create a loop'); return; }
    r.inputs = src.map(s => s.out);
    if (i && n.from.includes(INPUT)) { r.errors.push('only block 0 can read the image. An Ultralytics YAML has no way to write this link'); return; }
    if (n.module !== 'Pick' && !def.measured && src.some(s => s.maps)) { r.errors.push(`${label(n.from[src.findIndex(s => s.maps)])} is a whole backbone that gives several maps. Read one of them through a Pick block`); return; }
    if (!def.own && !def.measured && src.some(s => s.vector)) { r.errors.push(`${label(n.from[src.findIndex(s => s.vector)])} gives a list of numbers, not a map. Only your own modules can read a list`); return; }
    if (src.some(s => !s.out)) { r.blocked = true; r.waitsFor = n.from.find(id => !get(id).out); return; }
    try {
      if (!isInt(n.repeats) || n.repeats < 1) throw new Error('repeats must be a whole number above 0');
      const C = new Cost();
      if (n.module === 'Concat') {
        readArgs(def, n.args.length ? n.args : [1]);
        const [, h, w] = src[0].out, bad = src.findIndex(s => s.out[1] !== h || s.out[2] !== w);
        if (bad > 0) throw new Error(`sizes differ: ${label(n.from[0])} gives ${h} x ${w}, ${label(n.from[bad])} gives ${src[bad].out[1]} x ${src[bad].out[2]}`);
        r.out = [src.reduce((s, x) => s + x.out[0], 0), h, w];
        r.rf = Math.max(...src.map(s => s.rf)); r.jump = src[0].jump;
      } else if (n.module === 'Backbone') {
        if (n.repeats !== 1) throw new Error('a backbone cannot be repeated');
        if (n.from[0] !== INPUT) throw new Error('a backbone must read the image, so it must be block 0');
        const { b, outs, deep } = backboneOf(n.args);
        const F = backboneFields(b); r.maps = outs.map(o => [o.c, mapSize(imgsz, o.stride), mapSize(imgsz, o.stride)]); r.out = [deep.c, mapSize(imgsz, deep.stride), mapSize(imgsz, deep.stride)]; r.backbone = b; r.taps = outs; r.rfTaps = outs.map(o => F ? F.rf[o.end] : NaN); r.localTaps = outs.map(o => F ? F.local[o.end] : NaN); r.rfLocal = F ? F.local[deep.end] : NaN; r.rf = F ? F.rf[deep.end] : NaN; r.jump = deep.stride; r.measured = true;
        if (deep.macs === null) { r.unknown = true; res.unknown = true; }
        C.extra(deep.params, (deep.macs ?? 0) * (imgsz / b.input) ** 2); res.measured = true;
      } else if (n.module === 'Pick') {
        if (n.repeats !== 1) throw new Error('a Pick block cannot be repeated');
        const maps = src[0].maps, [c, k = 0] = n.args; if (!maps) throw new Error('a Pick block reads one map of a Backbone block. Connect it to the Backbone block');
        if (!isInt(k) || k < 0 || k >= maps.length) throw new Error(`the backbone gives ${maps.length} map${maps.length > 1 ? 's' : ''}, so the map number must be ${maps.length > 1 ? `0 to ${maps.length - 1}` : '0'}, not ${JSON.stringify(k)}`);
        if (c !== maps[k][0]) throw new Error(`map ${k} of the backbone has ${maps[k][0]} channels, not ${JSON.stringify(c)}. Write ${maps[k][0]}`);
        r.out = maps[k].slice(); r.inputs = [maps[k].slice()]; r.rf = src[0].rfTaps[k]; r.rfLocal = src[0].localTaps[k]; r.jump = src[0].taps[k].stride; r.measured = true; r.tap = src[0].taps[k];
      } else if (def.fuse) {
        if (n.repeats !== 1) throw new Error('a block with several inputs cannot be repeated');
        const a = readArgs(def, n.args); r.out = def.fuse(C, def.free ? a.list : a, src.map(x => x.out)); r.args = a; r.jump = src[0].jump * (def.own ? def.rf()[1] : 1);
        r.rf = def.free ? NaN : a.pattern === 'channel' ? Infinity : Math.max(...(a.cross ? src : src.slice(0, 1)).map(x => x.rf + (a.pattern === 'window' ? (a.window - 1) : 2) * src[0].jump));
      } else if (def.measured) {
        const e = MEASURED[n.meas];
        if (!e) throw new Error(`YOLOscope has no formulas for ${n.module}. Measure it in Ultralytics with the Python helper: Model, Load from Ultralytics, or Measure again on this block`);
        if (e.sig !== measureSig(g, n)) throw new Error(`its arguments, repeats, scale or classes changed after it was measured. Measure it again in Ultralytics`);
        const got = src.map(s => s.maps ? s.maps.map(q => q[0]) : s.out[0]), want = e.ins.length === 1 && src.length === 1 ? e.ins : e.ins;
        if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`it was measured with ${JSON.stringify(want.length === 1 ? want[0] : want)} input channels, but ${JSON.stringify(got.length === 1 ? got[0] : got)} arrive now. Measure it again in Ultralytics`);
        const s0 = src[0], h = s0.maps ? s0.maps[0][1] : s0.out[1], size = st => Math.max(1, Math.ceil(h * e.inStride / st - 1e-9));
        if (e.maps) { r.maps = e.maps.map(([c, st]) => [c, size(st), size(st)]); r.out = r.maps[r.maps.length - 1]; }
        else if (e.out) r.out = [e.out[0], size(e.out[1]), size(e.out[1])];
        else {
          const now = src.reduce((t, s) => t + (s.out && s.out.length === 3 && !s.vector ? s.out[1] * s.out[2] : 0), 0);
          r.out = e.vector.map(v => e.anchors && v === e.anchors && now ? now : v); r.vector = true;
        }
        C.extra(e.params, (e.macs ?? 0) * (imgsz / e.imgsz) ** 2); if (e.macs === null) { r.unknown = true; res.unknown = true; }
        r.measured = true; r.entry = e;
        const F = e.b ? backboneFields(e.b) : null, end = e.ends?.[e.ends.length - 1], j0 = Math.max(...src.map(s => s.jump || 1)), r0 = Math.max(...src.map(s => s.rf ?? NaN));
        if (F && end && !e.head) { const lr = F.rf[end]; r.rf = lr === Infinity ? Infinity : r0 + (lr - 1) * j0; r.jump = r.out && !r.vector ? imgsz / r.out[1] : j0 * F.jump[end]; }
        else { r.rf = e.head ? Math.max(...src.map(s => s.rf)) : NaN; r.jump = r.out && !r.vector && r.out.length === 3 ? imgsz / r.out[1] : null; }
        if (e.head && src.every(s => s.out && !s.vector && !s.maps)) { const strides = src.map(s => imgsz / s.out[1]); r.strides = strides; res.strides = strides; r.jump = null; }
      } else if (n.module === 'Detect') {
        const a = readArgs(def, n.args), nc = a.nc === 'nc' ? g.nc : a.nc;
        if (!isInt(nc) || nc < 1) throw new Error('the class count must be a whole number above 0');
        if (nc !== g.nc) throw new Error(`Detect is fixed to ${nc} classes but the model has ${g.nc}. Use "nc"`);
        const strides = src.map(s => imgsz / s.out[1]);
        const d = detectCost(src.map(s => s.out[0]), src.map(s => s.out.slice(1)), nc, g.regMax, legacy, g.end2end);
        C.add(d.C); r.detect = d; r.strides = strides; r.out = [nc + 4 * g.regMax, d.anchors, 1]; r.rf = Math.max(...src.map(s => s.rf + 4 * s.jump)); r.jump = null;
        res.strides = strides; res.anchors = d.anchors;
        if (strides.some((s, k) => k && s <= strides[k - 1])) r.errors.push(`inputs must go from fine to coarse, but their strides are ${strides.join(', ')}`);
      } else {
        const cin = src[0].out[0], reps = scaledRepeats(g, n.repeats); let raw = n.args.slice();
        if (def.kind === 'base') {
          if (!isInt(raw[0]) || raw[0] < 1) throw new Error('output channels must be a whole number above 0');
          raw[0] = scaleChannels(g, raw[0]);
          if (n.module === 'C3k2' && 'mlx'.includes(g.scale)) raw[1] = true;
          if (n.module === 'A2C2f' && 'lx'.includes(g.scale)) raw.push(true, 1.2);
          if (n.module === 'C3k2' || n.module === 'A2C2f') legacy = false;
        }
        const a = readArgs(def, raw); let shape = src[0].out, rf = src[0].rf, jump = src[0].jump;
        const inner = def.repeat ? reps : 1, outer = def.repeat ? 1 : reps;
        for (let k = 0; k < outer; k++) {
          if (k && shape[0] !== cin) throw new Error(`repeating ${n.module} needs equal input and output channels, but ${cin} arrive and ${shape[0]} leave`);
          shape = def.run(C, a, shape, inner);
          const [add, s] = def.rf(a, inner); rf += add === Infinity ? Infinity : add * jump; jump *= s;
        }
        r.out = shape; r.rf = rf; r.jump = jump; r.repeats = reps; r.args = a;
      }
      if (def.unknown) { r.unknown = true; res.unknown = true; }
      if (def.own) { res.stated = true; r.vector = def.own.size === 'list' || (def.own.size === 'same' && !!src[0].vector); if (!r.vector && src[0].vector) throw new Error('the output size follows the first input, but that is a list of numbers. Connect a map first'); }
      r.stride = r.out && !r.vector && !r.maps && !isHead(n) ? imgsz / r.out[1] : null;
      r.pairs = tokenPairs(n.module, r); r.params = C.p; r.fusedParams = C.fp; r.gflops = C.m * 2 / 1e9; r.fusedGflops = C.fm * 2 / 1e9; r.attnGflops = C.attn * 2 / 1e9;
    } catch (e) { r.errors.push(e.message); r.out = null; }
  });
  const last = g.nodes[g.nodes.length - 1], used = new Set(last ? [last.id] : []);
  for (let i = g.nodes.length - 1; i >= 0; i--) if (used.has(g.nodes[i].id)) g.nodes[i].from.forEach(f => used.add(f));
  for (const n of g.nodes) {
    const r = R[n.id];
    r.unused = !used.has(n.id);
    res.params += r.params; res.fusedParams += r.fusedParams; res.gflops += r.gflops; res.fusedGflops += r.fusedGflops; res.attnGflops += r.attnGflops;
    if (r.errors.length) res.errors++; if (r.blocked) res.blocked = (res.blocked || 0) + 1;
  }
  res.ok = !res.errors && !res.blocked;
  return res;
}

/* The traced layers of an outside backbone, grouped by their PyTorch names, such as layer1 and layer1.0. */
function backboneInterior(n, r, inputs, all, push, group, ops) {
  const b = r.backbone, G = b.graph, byId = Object.fromEntries(G.map(x => [x.id, x])), F = backboneFields(b), need = new Set(), stack = r.taps.map(o => o.end);
  while (stack.length) { const q = stack.pop(); if (q === 'in' || need.has(q)) continue; need.add(q); byId[q].from.forEach(f => stack.push(f)); }
  const list = G.filter(x => need.has(x.id)); let lastLayer = '';
  const child = b.kind === 'torchvision' ? b.outputs.map(o => o.layer).sort((p, q) => q.length - p.length) : [];
  const torchPath = layer => { if (!layer) return undefined; if (b.kind !== 'torchvision') return b.kind === 'ultra' ? layer : 'body.' + layer; const c = child.find(x => layer === x || layer.startsWith(x + '.')); if (!c) return undefined; const o = b.outputs.find(x => x.layer === c); return 'body.' + o.tap + layer.slice(c.length); };
  const segs = list.map(x => { const l = x.layer || lastLayer; if (x.layer) lastLayer = x.layer; return l.split('.'); });
  let common = 0; while (segs.every(s => s.length > common + 1 && s[common] === segs[0][common])) common++;
  const key1 = s => s.slice(0, common + 1).join('.'), key2 = s => { let k = common + 1; while (k < s.length - 1 && /\D/.test(s[k])) k++; return s.length > k + 1 ? s.slice(0, k + 1).join('.') : null; };
  const ends = new Map(r.taps.map((o, k) => [o.end, k])), ids = { in: 'in:0' }, H = r.out[1] / mapSize(b.input, r.taps.find(o => o.end).stride) || 1;
  const words = { bn: 'Batch norm', ln: 'Layer norm', linear: 'Linear', mean: 'Average over the map', add: 'Add', mul: 'Multiply cell by cell', cat: 'Concat', weight: 'Learned scale', avgpool: 'Average pool' };
  const make = (L, x) => { const f = x.from.map(q => ids[q]).filter(Boolean), src = x.from.length ? all[ids[x.from[0]]] : null, [ci, hi, wi] = src ? src.out : [0, 0, 0], out = x.out ? x.out.slice() : src ? src.out.slice() : [1, 1, 1], tap = ends.get(x.id);
    let title = words[x.kind] || x.name || x.kind, kind = 'plain', fuse, m = 0;
    if (x.kind === 'conv') { const dw = x.g > 1 && x.g === x.c1; title = `${dw ? 'Depthwise conv' : 'Conv'} ${x.k} × ${x.k}${x.s > 1 ? `, stride ${x.s}` : ''}`; kind = 'conv'; m = x.c2 * out[1] * out[2] * x.c1 / x.g * x.k * x.k; fuse = { type: 'conv', c1: x.c1, c2: x.c2, k: x.k, s: x.s, g: x.g, d: x.d || 1, pad: x.p, bias: x.bias, h: hi, w: wi }; }
    else if (x.kind === 'maxpool') { title = `Max pool ${x.k} × ${x.k}, stride ${x.s}`; kind = 'pool'; }
    else if (x.kind === 'act') { title = x.act || 'Activation'; fuse = { type: 'act' }; }
    else if (x.kind === 'bn') fuse = { type: 'bn' };
    else if (x.kind === 'add') { kind = 'route'; fuse = { type: 'add' }; }
    else if (x.kind === 'cat') { kind = 'route'; fuse = { type: 'cat' }; }
    else if (x.kind === 'linear') { kind = 'conv'; m = x.c1 * x.c2 * out[1] * out[2]; }
    const id = push(L, { title, kind, from: f.length ? f : [], out, p: x.params, m, path: torchPath(x.layer), rf: F.rf[x.id], jump: F.jump[x.id], fuse, lin: x.kind === 'linear' ? { c1: x.c1, c2: x.c2, bias: x.bias } : undefined, why: `${x.layer ? `"${x.layer}" in ${b.label}. ` : ''}${tap !== undefined ? `This is map ${tap} of the block. ` : ''}Traced in PyTorch by probe_backbone.py at ${b.input} px.` }); ids[x.id] = id; return id; };
  const top = new Map(); list.forEach((x, k) => { const a = key1(segs[k]); if (!top.has(a)) top.set(a, []); top.get(a).push([x, segs[k]]); });
  for (const [a, rows] of top) {
    const sub = new Map(); rows.forEach(([x, s]) => { const q = key2(s) || a; if (!sub.has(q)) sub.set(q, []); sub.get(q).push(x); });
    group(ops, a, torchPath(a), [ids[rows[0][0].from.find(q => ids[q]) ?? 'in'] || 'in:0'], `${rows.length} steps of ${b.label}.`, K => { let last; for (const [q, xs] of sub) { if (sub.size > 1 && q !== a) last = group(K, q, torchPath(q), [ids[xs[0].from.find(z => ids[z]) ?? 'in'] || 'in:0'], `${xs.length} steps.`, L => { let y; xs.forEach(x => { y = make(L, x); }); return y; }); else xs.forEach(x => { last = make(K, x); }); } return last; });
  }
  return { module: n.module, inputs, ops, byId: all, traced: true, scaled: S0 => S0 };
}

/* ---------- 6b. Inside a block ----------
   A tree of inner layers. `path` is the layer's real PyTorch name below model.<block>, so it can be checked against
   Ultralytics. `from` holds op ids; 'in:0' is the first input of the block or group. Costs are for the training form. */
function interior(g, id, ev = evaluate(g)) {
  const n = g.nodes[at(g, id)], r = ev.nodes[id]; if (!r.out) throw new Error('fix this block first, then open it');
  const all = {}, actName = String(g.activation || 'SiLU').replace(/^nn\.|\(.*$/g, ''); let count = 0;
  const src = n.from.map(f => f === INPUT ? { rf: 1, jump: 1 } : ev.nodes[f]), inputs = r.inputs.map((out, k) => ({ id: 'in:' + k, title: n.from[k] === INPUT ? 'Image' : `From block ${at(g, n.from[k])}`, out, rf: src[k].rf, jump: src[k].jump }));
  inputs.forEach(i => all[i.id] = i);
  const get = x => all[x];
  const push = (L, o) => { o.id = 'o' + count++; const f = o.from.map(get); o.p ??= 0; o.m ??= 0; o.rf ??= Math.max(...f.map(x => x.rf)) + (o.k ? (o.k - 1) * f[0].jump : 0); o.jump ??= f[0].jump * (o.s ?? 1); all[o.id] = o; L.push(o); return o.id; };
  const group = (L, title, path, from, why, fill, kind = 'group') => { const kids = [], last = fill(kids); const e = get(last); return push(L, { title, path, from, why, kind, kids, out: e.out, rf: e.rf, jump: e.jump, p: kids.reduce((s, k) => s + k.p, 0), m: kids.reduce((s, k) => s + k.m, 0) }); };
  const whyConv = (k, s, gr, c1) => s > 1 ? 'Halves the map. Fine detail is lost here.' : gr > 1 && gr === c1 ? 'Looks around each cell, one channel at a time.' : k > 1 ? `Each cell also looks at a ${k} × ${k} neighbourhood.` : 'Mixes channels. No cell looks at its neighbours.';
  const conv = (L, path, from, c2, k = 1, s = 1, o = {}) => {
    const x = get(from), [c1, h, w] = x.out, C = new Cost(), [H, W] = C.conv(c1, c2, k, s, h, w, { ...o, bn: false, bias: o.plain }), out = [c2, H, W], gr = o.g ?? 1, dw = gr > 1 && gr === c1, j = p => path ? path + '.' + p : p, eff = ((o.d ?? 1) * (k - 1)) + 1;
    const name = `${dw ? 'Depthwise conv' : 'Conv'} ${k} × ${k}${s > 1 ? `, stride ${s}` : ''}`;
    if (o.plain) return push(L, { title: name + ', plain', path, kind: 'conv', from: [from], out, p: C.p, m: C.m, k: eff, s, fuse: { type: 'conv', c1, c2, k, s, g: gr, d: o.d ?? 1, pad: o.p ?? Math.floor(eff / 2), bias: true, h, w }, why: o.why || whyConv(k, s, gr, c1) });
    return group(L, name, path, [from], o.why || whyConv(k, s, gr, c1), K => {
      let y = push(K, { title: 'Weights', path: j('conv'), kind: 'conv', from: [from], out, p: C.p, m: C.m, k: eff, s, fuse: { type: 'conv', c1, c2, k, s, g: gr, d: o.d ?? 1, pad: o.p ?? Math.floor(eff / 2), bias: false, h, w }, why: `${c2} filters of ${k} × ${k} × ${c1 / gr}.` });
      y = push(K, { title: 'Batch norm', path: j('bn'), kind: 'plain', from: [y], out, p: 2 * c2, m: 4 * c2 * H * W, fuse: { type: 'bn' }, why: 'Rescales each channel. Merged into the weights for inference.' });
      return o.act === false ? y : push(K, { title: actName, path: j('act'), kind: 'plain', from: [y], out, fuse: { type: 'act' }, why: 'The non-linear step. Without it, layers would collapse into one.' });
    }, 'conv');
  };
  const add = (L, a, b, why) => push(L, { fuse: { type: 'add' }, title: 'Add', kind: 'route', from: [a, b], out: get(a).out, why: why || 'Adds the input back, so a weak signal is not overwritten.' });
  const cat = (L, from, why) => push(L, { fuse: { type: 'cat' }, title: 'Concat', kind: 'route', from, out: [from.reduce((s, f) => s + get(f).out[0], 0), ...get(from[0]).out.slice(1)], why: why || 'Keeps every earlier version side by side.' });
  const split = (L, from, c, which, why) => push(L, { title: `Split: ${which} half`, kind: 'route', from: [from], out: [c, ...get(from).out.slice(1)], why });
  const bott = (L, path, from, c, gr, e, k, shortcut) => group(L, 'Bottleneck', path, [from], shortcut ? 'Refines the features and adds the input back.' : 'Refines the features. No shortcut here.', K => {
    const a = conv(K, path + '.cv1', from, Math.trunc(c * e), k[0]), b = conv(K, path + '.cv2', a, c, k[1], 1, { g: gr }); return shortcut ? add(K, b, from) : b;
  });
  const c3 = (L, path, from, c2, cnt, gr, e, k, shortcut) => {
    const m = Math.trunc(c2 * e), q = path ? path + '.' : ''; let a = conv(L, q + 'cv1', from, m); for (let i = 0; i < cnt; i++) a = bott(L, `${q}m.${i}`, a, m, gr, 1, k, shortcut);
    return conv(L, q + 'cv3', cat(L, [a, conv(L, q + 'cv2', from, m, 1, 1, { why: 'A side path around the bottlenecks.' })]), c2);
  };
  const c3kG = (L, path, from, c, gr, shortcut) => group(L, 'C3k', path, [from], 'A small C3 block: two bottlenecks and a side path.', K => c3(K, path, from, c, 2, gr, .5, [3, 3], shortcut));
  const mix = (L, from, ops, title, why) => push(L, { title, kind: 'attn', from: [from], out: get(from).out[0] === undefined ? get(from).out : ops.out, m: ops.m, rf: Infinity, why });
  const psa = (L, path, from) => group(L, 'Attention block', path, [from], 'Attention, then a small channel mixer.', K => {
    const [c, h, w] = get(from).out, heads = Math.max(Math.floor(c / 64), 1), hd = c / heads, kd = Math.trunc(hd * .5), N = h * w;
    const at1 = group(K, 'Self-attention', path + '.attn', [from], `Every cell is compared with all ${N} cells.`, A => {
      const q = conv(A, path + '.attn.qkv', from, c + 2 * kd * heads, 1, 1, { act: false, why: 'Makes queries, keys and values.' });
      const v = push(A, { title: 'Values', kind: 'route', from: [q], out: [c, h, w], why: 'The part of the output that carries the content.' });
      const m = mix(A, q, { m: N * N * heads * (kd + hd), out: [c, h, w] }, `Compare ${N} × ${N}`, `${heads} head${heads > 1 ? 's' : ''}. Cost grows with the square of the map size.`), pe = conv(A, path + '.attn.pe', v, c, 3, 1, { g: c, act: false, why: 'Adds position, which attention alone does not know.' });
      return conv(A, path + '.attn.proj', add(A, m, pe, 'Joins content and position.'), c, 1, 1, { act: false });
    }), s1 = add(K, at1, from), f1 = conv(K, path + '.ffn.0', s1, c * 2), f2 = conv(K, path + '.ffn.1', f1, c, 1, 1, { act: false }); return add(K, f2, s1);
  });
  const area = (L, path, from, mlp, ar) => group(L, 'Area attention block', path, [from], 'Attention inside areas, then a small channel mixer.', K => {
    const [c, h, w] = get(from).out, N = h * w, heads = c / 32;
    const at1 = group(K, 'Area attention', path + '.attn', [from], ar > 1 ? `The map is cut into ${ar} areas of ${N / ar} cells.` : `Every cell is compared with all ${N} cells.`, A => {
      const q = conv(A, path + '.attn.qkv', from, c * 3, 1, 1, { act: false, why: 'Makes queries, keys and values.' }), v = push(A, { title: 'Values', kind: 'route', from: [q], out: [c, h, w], why: 'The part of the output that carries the content.' });
      const m = mix(A, q, { m: 2 * ar * (N / ar) * (N / ar) * c, out: [c, h, w] }, `Compare ${N / ar} × ${N / ar}${ar > 1 ? `, ${ar} times` : ''}`, `${heads} head${heads > 1 ? 's' : ''}. Cost grows with the square of the area size.`), pe = conv(A, path + '.attn.pe', v, c, 7, 1, { g: c, act: false, why: 'Adds position, which attention alone does not know.' });
      return conv(A, path + '.attn.proj', add(A, m, pe, 'Joins content and position.'), c, 1, 1, { act: false });
    }), s1 = add(K, at1, from), f1 = conv(K, path + '.mlp.0', s1, Math.trunc(c * mlp)), f2 = conv(K, path + '.mlp.1', f1, c, 1, 1, { act: false }); return add(K, f2, s1);
  });
  const flat = (L, title, path, from, c, h, w, p, m, why) => push(L, { title, path, kind: 'conv', from: [from], out: [c, h, w], p, m, rf: Infinity, why });
  const light = (L, q, from) => {
    const [c, h, w] = get(from).out, pool = (t, why, H = 1, W = 1) => push(L, { title: t, kind: 'pool', from: [from], out: [c, H, W], rf: Infinity, why }), scale = (y, why) => push(L, { title: 'Multiply', kind: 'route', from: [from, y], out: [c, h, w], rf: Infinity, why });
    if (n.module === 'ECAAttn') { const k = ecaKernel(c); return scale(flat(L, `1D conv, size ${k}`, q + 'conv', pool('Average over the map', 'One number per channel. Position is gone.'), c, 1, 1, k, c * k, 'Each channel looks at its neighbours in the channel list.'), 'Turns whole channels up or down.'); }
    if (n.module === 'CoordAttn') {
      const m = Math.max(8, Math.floor(c / 32)), y = push(L, { title: 'Average per row and per column', kind: 'pool', from: [from], out: [c, h + w, 1], rf: Infinity, why: 'Keeps position along one direction at a time.' }), x = conv(L, q + 'mix', y, m, 1, 1, { why: 'Squeezes the channels.' });
      const a1 = flat(L, 'Row weights', q + 'row', x, c, h, 1, m * c + c, h * m * c, 'One weight per row and channel.'), a2 = flat(L, 'Column weights', q + 'col', x, c, 1, w, m * c + c, w * m * c, 'One weight per column and channel.'); return push(L, { title: 'Multiply', kind: 'route', from: [from, a1, a2], out: [c, h, w], rf: Infinity, why: 'Strengthens the rows and columns that matter.' });
    }
    const m = Math.max(8, Math.floor(c / 16)), se = n.module === 'SEAttn', av = pool(se ? 'Average over the map' : 'Average and maximum over the map', 'One number per channel. Position is gone.'), f1 = flat(L, 'Squeeze', q + 'fc1', av, m, 1, 1, c * m + (se ? m : 0), (se ? 1 : 2) * c * m, `${c} channels down to ${m}.`), y = scale(flat(L, 'Expand', q + 'fc2', f1, c, 1, 1, c * m + (se ? c : 0), (se ? 1 : 2) * c * m, 'One weight per channel.'), 'Turns whole channels up or down.');
    if (se) return y; const z = push(L, { title: 'Channel average and maximum', kind: 'pool', from: [y], out: [2, h, w], why: 'Two maps that keep position.' }); return push(L, { title: 'Multiply', kind: 'route', from: [y, flat(L, 'Conv 7 × 7, plain', q + 'spatial', z, 1, h, w, 98, 98 * h * w, 'One weight per cell.')], out: [c, h, w], why: 'Strengthens the places that matter.' });
  };
  const ops = [], a = r.args, reps = r.repeats;
  if (M[n.module].measured) {
    const e = r.entry;
    if (e?.b) {
      /* the traced layers, with receptive fields counted from the block's input in image pixels */
      const L = backboneFields(e.b), s0 = inputs[0], j0 = s0.jump || 1, r0 = s0.rf ?? 1, rf = {}, jump = {}, local = {};
      for (const k of Object.keys(L.rf)) { rf[k] = L.rf[k] === Infinity ? Infinity : r0 + (L.rf[k] - 1) * j0; jump[k] = j0 * L.jump[k]; local[k] = L.local[k] === -Infinity ? -Infinity : r0 + (L.local[k] - 1) * j0; }
      const b = { ...e.b, fields: { rf, jump, local } }, outStride = r.out && !r.vector ? (r.out[1] ? e.imgsz / Math.ceil(e.imgsz * 1 / (ev.imgsz / r.out[1])) : 1) : e.inStride;
      return backboneInterior(n, { ...r, backbone: b, taps: e.ends.map(end => ({ end, stride: r.out && !r.vector ? ev.imgsz / r.out[1] : e.inStride, layer: '' })) }, inputs, all, push, group, ops);
    }
    push(ops, { title: n.module, path: '', kind: 'attn', from: inputs.map(i => i.id), out: r.out, p: r.params, m: r.gflops * 1e9 / 2, rf: NaN, why: `Measured in Ultralytics.${e?.why ? ` Its layers could not be recorded: ${e.why}` : ''}` });
    return { module: n.module, inputs, ops, byId: all };
  }
  if (n.module === 'Backbone' && r.backbone.graph) return backboneInterior(n, r, inputs, all, push, group, ops);
  if (n.module === 'Backbone') {
    const b = r.backbone, k = (ev.imgsz / b.input) ** 2, order = [...new Set(r.taps)].sort((x, y) => x.params - y.params || x.tap - y.tap); let prev = 'in:0', pp = 0, pm = 0, first = b.outputs[0].tap;
    for (const o of order) { const one = b.kind !== 'torchvision' || first === o.tap; prev = push(ops, { title: b.kind === 'torchvision' ? (one ? `Layer ${o.tap}` : `Layers ${first} to ${o.tap}`) : `Up to output ${o.tap}`, kind: 'conv', from: [prev], out: [o.c, mapSize(ev.imgsz, o.stride), mapSize(ev.imgsz, o.stride)], p: Math.max(0, o.params - pp), m: Math.max(0, (o.macs ?? 0) - pm) * k, rf: NaN, jump: o.stride, why: `${b.label}, ending at "${o.layer}". Map ${r.taps.indexOf(o)} of this block, with stride ${o.stride}. Measured in PyTorch by probe_backbone.py.` }); pp = Math.max(pp, o.params); pm = Math.max(pm, o.macs ?? 0); first = o.tap + 1; }
    return { module: n.module, inputs, ops, byId: all };
  }
  if (n.module === 'Pick') { push(ops, { title: `Map ${n.args[1] ?? 0} of the backbone`, kind: 'route', from: ['in:0'], out: r.out, rf: NaN, why: `Passes on the map that ends at "${r.tap.layer}", unchanged.` }); return { module: n.module, inputs, ops, byId: all }; }
  if (M[n.module].own) { push(ops, { title: n.module, path: '', kind: 'attn', from: inputs.map(i => i.id), out: r.out, p: r.params, m: r.gflops * 1e9 / 2, rf: NaN, why: 'Your own code. YOLOscope cannot look inside it.' }); return { module: n.module, inputs, ops, byId: all }; }
  if (n.module === 'NeckFusion') {
    const [c, h, w] = r.out, t = 'in:0', P = { plain: true }; let ctx = t;
    if (a.cross && inputs.length > 1) {
      const al = inputs.slice(1).map((x, i) => { const y = conv(ops, `align.${i}`, x.id, c, 1, 1, { act: false, why: 'Gives the other map the same number of channels.' }); return x.out[1] === h ? y : push(ops, { title: x.out[1] < h ? `Enlarge × ${h / x.out[1]}` : `Average × 1/${x.out[1] / h}`, kind: 'route', from: [y], out: [c, h, w], jump: src[0].jump, why: x.out[1] < h ? 'Copies cells of the coarse map.' : 'Averages cells of the fine map.' }); });
      ctx = al.length > 1 ? push(ops, { title: 'Add the other maps', kind: 'route', from: al, out: [c, h, w], why: 'One context map from all other scales.' }) : al[0];
    }
    let y; if (a.pattern === 'window') {
      const W = a.window, heads = Math.max(1, Math.floor(c / 32)), q = conv(ops, 'q', t, c, 1, 1, { act: false, why: 'What each cell of the target is looking for.' }), kv = conv(ops, 'kv', ctx, 2 * c, 1, 1, { act: false, why: 'What the context offers.' }), nw = Math.ceil(h / W) * Math.ceil(w / W), k = push(ops, { title: 'Keys and values', kind: 'route', from: [kv], out: [c, h, w], why: 'Half of the channels each.' });
      const m = push(ops, { title: `Compare inside ${W} × ${W} windows`, kind: 'attn', from: [q, k], out: [c, h, w], m: 2 * nw * W ** 4 * c, rf: Math.max(get(q).rf, get(k).rf) + (W - 1) * src[0].jump, jump: src[0].jump, why: `${nw} windows, ${heads} head${heads > 1 ? 's' : ''}. A defect is compared with its surroundings only.` });
      y = add(ops, m, conv(ops, 'pe', k, c, 3, 1, { g: c, act: false, why: 'Adds position, which attention alone does not know.' }), 'Joins content and position.');
    } else if (a.pattern === 'channel') { const m = Math.max(8, Math.floor(c / 16)), p = push(ops, { title: 'Average over the map', kind: 'pool', from: [ctx], out: [c, 1, 1], rf: Infinity, why: 'One number per channel.' }); y = push(ops, { title: 'Multiply', kind: 'route', from: [ctx, flat(ops, 'Expand', 'fc2', flat(ops, 'Squeeze', 'fc1', p, m, 1, 1, c * m + m, c * m, `${c} channels down to ${m}.`), c, 1, 1, c * m + c, c * m, 'One weight per channel.')], out: [c, h, w], rf: Infinity, why: 'Turns whole channels up or down.' }); }
    else y = conv(ops, 'mix', ctx, c, 3, 1, { g: c, why: 'No attention: a cheap look at the neighbours.' });
    y = conv(ops, 'proj', y, c, 1, 1, { act: false });
    if (a.gate) { const g2 = conv(ops, 'gate', cat(ops, [t, ctx], 'The target and its context, side by side.'), 1, 1, 1, { ...P, why: 'One value from 0 to 1 per cell. Learns to mute plain board.' }); y = push(ops, { title: 'Multiply by the gate', kind: 'route', from: [y, g2], out: [c, h, w], why: 'Background cells add little.' }); }
    add(ops, y, t, 'Adds the original map back, so detail is never lost.'); return { module: n.module, inputs, ops, byId: all };
  }
  const body = (L, pre, from) => {
    const q = pre ? pre + '.' : '', c = get(from).out[0], act = a.act === false ? { act: false } : {};
    switch (n.module) {
      case 'Conv': return conv(L, pre, from, a.c2, a.k, a.s, { p: a.p, g: a.g, d: a.d, ...act });
      case 'DWConv': return conv(L, pre, from, a.c2, a.k, a.s, { g: gcd(c, a.c2), d: a.d, ...act });
      case 'GhostConv': { const x = conv(L, q + 'cv1', from, a.c2 / 2, a.k, a.s, { g: a.g, ...act }); return cat(L, [x, conv(L, q + 'cv2', x, a.c2 / 2, 5, 1, { g: a.c2 / 2, why: 'Makes the second half of the maps cheaply.', ...act })], 'Real maps and cheap maps side by side.'); }
      case 'SCDown': return conv(L, q + 'cv2', conv(L, q + 'cv1', from, a.c2), a.c2, a.k, a.s, { g: a.c2, act: false });
      case 'RepConv': { const s = add(L, conv(L, q + 'conv1', from, a.c2, 3, a.s, { p: 1, g: a.g, act: false }), conv(L, q + 'conv2', from, a.c2, 1, a.s, { p: 0, g: a.g, act: false }), 'Two training branches. They merge into one 3 × 3 conv for inference.'); return a.act === false ? s : push(L, { title: actName, path: q + 'act', kind: 'plain', fuse: { type: 'act' }, from: [s], out: get(s).out, why: 'The non-linear step.' }); }
      case 'C2f': case 'C3k2': {
        const m = Math.trunc(a.c2 * a.e), x = conv(L, 'cv1', from, 2 * m), s0 = split(L, x, m, 'first', 'Goes straight to the end, so early detail survives.'), s1 = split(L, x, m, 'second', 'Goes through the inner blocks, and is also kept.'), keep = [s0, s1]; let y = s1;
        for (let i = 0; i < reps; i++) { y = n.module === 'C2f' ? bott(L, 'm.' + i, y, m, a.g, 1, [3, 3], a.shortcut) : a.attn ? psa(L, `m.${i}.1`, bott(L, `m.${i}.0`, y, m, a.g, .5, [3, 3], a.shortcut)) : a.c3k ? c3kG(L, 'm.' + i, y, m, a.g, a.shortcut) : bott(L, 'm.' + i, y, m, a.g, .5, [3, 3], a.shortcut); keep.push(y); }
        return conv(L, 'cv2', cat(L, keep, `${keep.length} versions of ${m} channels, from raw to most refined.`), a.c2, 1, 1, { why: 'Chooses what to keep from all versions.' });
      }
      case 'C3': return c3(L, '', from, a.c2, reps, a.g, a.e, [1, 3], a.shortcut);
      case 'A2C2f': {
        const m = Math.trunc(a.c2 * a.e), keep = [conv(L, 'cv1', from, m)]; let y = keep[0];
        for (let i = 0; i < reps; i++) { if (a.a2) for (const j of [0, 1]) y = area(L, `m.${i}.${j}`, y, a.mlp, a.area); else y = c3kG(L, 'm.' + i, y, m, a.g, a.shortcut); keep.push(y); }
        y = conv(L, 'cv2', cat(L, keep), a.c2);
        if (a.a2 && a.residual) { y = push(L, { title: 'Scale each channel', path: 'gamma', kind: 'plain', from: [y], out: get(y).out, p: a.c2, why: 'Learned strength of the refinement, starting near zero.' }); y = add(L, y, from); } return y;
      }
      case 'C2PSA': { const m = Math.trunc(c * a.e), x = conv(L, 'cv1', from, 2 * m), s0 = split(L, x, m, 'first', 'Skips attention.'); let y = split(L, x, m, 'second', 'Goes through attention.'); for (let i = 0; i < reps; i++) y = psa(L, 'm.' + i, y); return conv(L, 'cv2', cat(L, [s0, y], 'Plain and attended features side by side.'), c); }
      case 'SPPF': {
        const m = Math.floor(c / 2), keep = [conv(L, q + 'cv1', from, m, 1, 1, n.args.length <= 2 ? {} : { act: false })]; for (let i = 0; i < a.n; i++) keep.push(push(L, { title: `Max pool ${a.k} × ${a.k}`, kind: 'pool', from: [keep[i]], out: get(keep[i]).out, k: a.k, why: 'Keeps the strongest response nearby. Exact position blurs.' }));
        const y = conv(L, q + 'cv2', cat(L, keep, 'Views of growing size side by side.'), a.c2); return a.shortcut && c === a.c2 ? add(L, y, from) : y;
      }
      case 'ShuffleStage': { let y = c === a.c2 ? from : conv(L, 'fit', from, a.c2, 1, 1, { why: 'Sets the number of channels.' }); const m = a.c2 / 2; for (let i = 0; i < reps; i++) { const y0 = y; y = group(L, 'Shuffle unit', `m.${i}`, [y0], 'Works on one half, keeps the other.', K => { const s0 = split(K, y0, m, 'first', 'Passes untouched.'), s1 = split(K, y0, m, 'second', 'Goes through three cheap layers.'), z = conv(K, `m.${i}.2`, conv(K, `m.${i}.1`, conv(K, `m.${i}.0`, s1, m), m, 3, 1, { g: m, act: false }), m); return push(K, { title: 'Shuffle channels', kind: 'route', from: [s0, z], out: get(y0).out, why: 'Mixes both halves, so the next unit sees all channels.' }); }); } return y; }
      case 'GCNStage': case 'SAGEStage': case 'GATStage': case 'GraphFormerStage': {
        const kind = M[n.module].graph; let y = c === a.c2 ? from : conv(L, 'fit', from, a.c2, 1, 1, { why: 'Sets the number of channels.' });
        for (let i = 0; i < reps; i++) { const y0 = y, q2 = `m.${i}.`; y = group(L, 'Graph unit', `m.${i}`, [y0], 'Cells become nodes, linked by similarity.', K => {
          const [cc, h, w] = get(y0).out, H = Math.floor(h / a.pool), W = Math.floor(w / a.pool), N = H * W, all = (o, fr) => push(K, { from: fr, rf: Infinity, ...o }); let x = a.pool > 1 ? push(K, { title: `Average ${a.pool} × ${a.pool} cells`, kind: 'pool', from: [y0], out: [cc, H, W], k: a.pool, s: a.pool, why: 'Fewer nodes, less detail.' }) : y0;
          const e = conv(K, q2 + 'enter', x, cc), lk = all({ title: `Find ${a.k} links per node`, kind: 'attn', out: [a.k, H, W], m: N * N * cc, why: `Compares all ${N} nodes. This is the part whose cost grows with the square of the map.` }, [e]), nb = (f, t) => all({ title: t, kind: 'graph', out: [cc, H, W], why: 'Every linked node counts the same.' }, [f, lk]); let z;
          if (kind === 'gcn') z = conv(K, q2 + 'mix', nb(e, 'Average the linked nodes'), cc); else if (kind === 'sage') z = conv(K, q2 + 'mix', cat(K, [e, nb(e, 'Average the linked nodes')], 'The node itself, next to its neighbourhood.'), cc);
          else if (kind === 'gat') { const v = conv(K, q2 + 'value', e, cc, 1, 1, { act: false }), sc = all({ title: 'Score every link', path: q2 + 'score', kind: 'conv', out: [1, N, a.k], p: 2 * cc + 1, m: N * a.k * 2 * cc, why: 'Looks at both ends of each link.' }, [v, lk]); z = all({ title: 'Weighted sum of links', kind: 'graph', out: [cc, H, W], why: 'Important links count more.' }, [v, sc]); }
          else { const q3 = conv(K, q2 + 'q', e, cc, 1, 1, { act: false, why: 'What each node is looking for.' }), kv = conv(K, q2 + 'kv', e, 2 * cc, 1, 1, { act: false, why: 'What each node offers.' }); z = all({ title: `Attention over ${a.k} links`, kind: 'attn', out: [cc, H, W], m: 2 * N * a.k * cc, why: 'Compares a node only with its links.' }, [q3, kv, lk]); }
          z = conv(K, q2 + 'leave', z, cc, 1, 1, { act: false }); if (a.pool > 1) z = push(K, { title: `Enlarge × ${a.pool}`, kind: 'route', from: [z], out: [cc, h, w], jump: get(y0).jump, why: 'Back to the size of the map.' }); return add(K, z, y0);
        }); } return y;
      }
      case 'SEAttn': case 'ECAAttn': case 'CBAMAttn': case 'CoordAttn': return light(L, q, from);
      case 'nn.Upsample': return push(L, { title: `Upsample × ${a.scale}, ${a.mode}`, kind: 'route', from: [from], out: r.out, m: r.gflops * 1e9 / 2, jump: get(from).jump / a.scale, why: 'Copies each cell. It cannot bring back lost detail.' });
      case 'nn.MaxPool2d': return push(L, { title: `Max pool ${a.k} × ${a.k}, stride ${a.s}`, kind: 'pool', from: [from], out: r.out, k: a.k, s: a.s, why: 'Keeps the strongest response in each window.' });
    }
  };
  if (n.module === 'Concat') cat(ops, inputs.map(i => i.id), 'Joins coarse meaning with fine detail from an earlier block.');
  else if (n.module === 'Detect') {
    const reg = g.regMax, c2 = Math.max(16, Math.floor(r.inputs[0][0] / 4), reg * 4), c3w = Math.max(r.inputs[0][0], Math.min(g.nc, 100)); let legacy = true; g.nodes.forEach(x => { if (x.module === 'C3k2' || x.module === 'A2C2f') legacy = false; });
    const outs = [], heads = g.end2end ? ['', 'one2one_'] : [''];
    for (const h of heads) inputs.forEach((x, i) => {
      const P = `P${Math.log2(r.strides[i])}`, hn = h ? ', one-to-one copy' : '', b = `${h}cv2.${i}`, k = `${h}cv3.${i}`;
      const box = group(ops, `${P} box branch${hn}`, b, [x.id], 'Where is it? Predicts the four box edges.', K => conv(K, b + '.2', conv(K, b + '.1', conv(K, b + '.0', x.id, c2, 3), c2, 3), 4 * reg, 1, 1, { plain: true, why: reg > 1 ? `4 edges × ${reg} distance bins.` : '4 edge distances.' }));
      const cls = group(ops, `${P} class branch${hn}`, k, [x.id], 'What is it? One score per class and cell.', K => { let y = x.id; if (legacy) y = conv(K, k + '.1', conv(K, k + '.0', y, c3w, 3), c3w, 3); else { y = conv(K, k + '.0.1', conv(K, k + '.0.0', y, get(y).out[0], 3, 1, { g: get(y).out[0] }), c3w); y = conv(K, k + '.1.1', conv(K, k + '.1.0', y, c3w, 3, 1, { g: c3w }), c3w); } return conv(K, k + '.2', y, g.nc, 1, 1, { plain: true, why: `${g.nc} class scores.` }); });
      if (h === heads[heads.length - 1]) outs.push(box, cls);
    });
    const boxes = outs.filter((_, i) => i % 2 === 0), clss = outs.filter((_, i) => i % 2), N = r.out[1]; let d = push(ops, { title: reg > 1 ? 'DFL: bins to distances' : 'Decode boxes', path: reg > 1 ? 'dfl' : undefined, kind: 'detect', from: boxes, out: [4, N, 1], p: reg > 1 ? reg : 0, m: reg > 1 ? reg * 4 * N : 0, rf: r.rf, why: reg > 1 ? `Averages ${reg} bins into one distance per edge.` : 'Turns edge distances into boxes.' });
    push(ops, { title: 'Boxes and scores', kind: 'detect', from: [d, ...clss], out: [4 + g.nc, N, 1], rf: r.rf, why: `${N.toLocaleString('en-US')} candidate boxes, before filtering.` });
  } else { let y = 'in:0'; const outer = M[n.module].repeat ? 1 : reps; for (let i = 0; i < outer; i++) y = body(ops, outer > 1 ? String(i) : '', y); if (ops.length === 1 && ops[0].kids) { const only = ops.pop(); only.kids.forEach(k => ops.push(k)); } }
  return { module: n.module, inputs, ops, byId: all };
}

/* ---------- 7. Import and export ---------- */
const KNOWN = ['nc', 'scales', 'scale', 'activation', 'reg_max', 'end2end', 'backbone', 'head', 'depth_multiple', 'width_multiple', 'ch', 'channels', 'yaml_file', 'names'];
const guessScale = f => (/yolo(e-)?v?\d+([nslmx])/.exec(String(f || '').split(/[\\/]/).pop()) || [])[2] || '';
const guessFamily = f => { const m = /yolo(v?\d+)/.exec(String(f || '').split(/[\\/]/).pop()); return m ? 'yolo' + m[1] : ''; };
function normArg(v) {
  if (v === null || v === 'None') return null;
  if (typeof v === 'string') { const t = v.trim(); if (/^-?\d+$/.test(t)) return parseInt(t, 10); if (/^-?\d*\.\d+$/.test(t)) return parseFloat(t); if (t === 'True') return true; if (t === 'False') return false; return t; }
  return v;
}
/* A network without a telling file name: the family whose blocks it mostly keeps, or none. */
function lookalike(g) {
  let best = '', most = 0; for (const k of Object.keys(BASE).filter(x => !x.includes('-'))) { const b = baseline(k, 'n', g.nc); if (JSON.stringify(b.scales[g.scale]) !== JSON.stringify(g.scales[g.scale])) continue; b.scale = g.scale; const n = align(b, g).same.length / b.nodes.length; if (n > most) { most = n; best = k; } }
  return most >= .7 ? best : '';
}
function importYAML(text, opt = {}) {
  const d = parseYAML(text), warnings = [];
  if (!d || typeof d !== 'object' || Array.isArray(d)) throw new Error('This is not a model file: it needs "backbone" and "head" sections.');
  for (const k of ['backbone', 'head']) if (!Array.isArray(d[k]) || !d[k].length) throw new Error(`The "${k}" section is missing or empty.`);
  const extra = Object.keys(d).filter(k => !KNOWN.includes(k)), keepKeys = {};
  if (opt.measured) for (const k of extra.splice(0)) keepKeys[k] = d[k];
  if (extra.length) warnings.push(`Left out ${extra.map(k => `"${k}"`).join(', ')}: the detection parser does not read ${extra.length > 1 ? 'them' : 'it'}.`);
  const nc = d.nc ?? 80;
  if (!isInt(nc) || nc < 1) throw new Error('"nc" must be a whole number above 0.');
  let scales = {};
  if (d.scales) {
    if (typeof d.scales !== 'object' || Array.isArray(d.scales)) throw new Error('"scales" must map a letter to [depth, width, max_channels].');
    for (const [k, v] of Object.entries(d.scales)) {
      if (!Array.isArray(v) || v.length !== 3 || v.some(x => typeof x !== 'number' || !(x > 0))) throw new Error(`Scale "${k}" must be three numbers: [depth, width, max_channels].`);
      scales[k] = v.slice();
    }
  }
  if (!Object.keys(scales).length) {
    scales = { n: [d.depth_multiple ?? 1, d.width_multiple ?? 1, 100000] };
    warnings.push('The file has no "scales". Its depth and width multiples were kept as scale "n".');
  }
  let scale = opt.scale || (typeof d.scale === 'string' && d.scale) || guessScale(opt.filename);
  if (!scales[scale]) scale = Object.keys(scales)[0];
  const rows = [...d.backbone.map(r => [r, 'backbone']), ...d.head.map(r => [r, 'neck'])];
  if (rows.length > 300) throw new Error('More than 300 blocks. This bench is made for detector-sized graphs.');
  const g = { name: opt.name || String(opt.filename || 'imported').split(/[\\/]/).pop().replace(/\.ya?ml$/i, ''), family: opt.family ?? guessFamily(opt.filename), scale, nc, scales, activation: d.activation ?? null, regMax: d.reg_max ?? 16, end2end: !!d.end2end, nodes: [], next: 0 };
  if (!isInt(g.regMax) || g.regMax < 1) throw new Error('"reg_max" must be a whole number above 0.');
  rows.forEach(([row, section], i) => {
    const where = `Block ${i}`;
    if (!Array.isArray(row) || row.length !== 4) throw new Error(`${where} must have four parts: [from, repeats, module, args].`);
    let [from, repeats, module, args] = row;
    if (typeof module !== 'string') throw new Error(`${where}: the module name must be text.`);
    const meas = opt.measured?.layers?.[i];
    if ((!M[module] || M[module].measured) && meas) measuredModule(module, i === rows.length - 1);
    if (!M[module]) throw new Error(`${where} uses "${module}", which YOLOscope does not know. If it is your own, add it first under Ablate, Design, Write your own module. Then open this file again.`);
    const multi = M[module].kind === 'multi' || (!!M[module].measured && Array.isArray(from));
    if (!M[module].measured && multi !== Array.isArray(from)) throw new Error(`${where}: ${module} needs ${multi ? 'a list of inputs, such as [-1, 6]' : 'a single input, such as -1'}.`);
    const ids = (multi ? from : [from]).map(f => {
      if (!isInt(f)) throw new Error(`${where}: input ${JSON.stringify(f)} is not a block number.`);
      if (i === 0 && f === -1) return INPUT;
      const k = f < 0 ? i + f : f;
      if (k < 0 || k >= i) throw new Error(`${where}: input ${f} does not point to an earlier block.`);
      return g.nodes[k].id;
    });
    if (!ids.length) throw new Error(`${where}: ${module} has no inputs.`);
    if (!isInt(repeats) || repeats < 1) throw new Error(`${where}: repeats must be a whole number above 0.`);
    if (args === null) args = [];
    if (!Array.isArray(args)) throw new Error(`${where}: args must be a list.`);
    g.nodes.push({ id: newId(g), module, args: args.map(normArg), repeats, from: ids, section, note: '', ...(M[module].measured && multi ? { list: true } : {}) });
  });
  if (opt.measured) {
    const r = opt.measured; if (r.layers.length !== g.nodes.length) throw new Error(`Ultralytics built ${r.layers.length} blocks, but the file has ${g.nodes.length}.`);
    g.task = String(r.task || 'detect'); g.keep = keepKeys; if (r.channels && r.channels !== 3) g.keep.channels = r.channels;
    g.nodes.forEach((n, i) => { if (M[n.module].measured) measuredFrom(g, n, r.layers[i], r.imgsz || 640, i === g.nodes.length - 1); });
  }
  const det = g.nodes.filter(isHead);
  if (det.length !== 1 || g.nodes[g.nodes.length - 1] !== det[0]) throw new Error(opt.measured ? 'The model must end with its one head.' : 'The model must have exactly one Detect block, and it must be the last one.');
  if (!g.family) { const f = lookalike(g); if (f) { g.family = f; warnings.push(`It looks like ${BASE[f].label}, so a training pack can start from its stock weights.`); } }
  return { graph: g, warnings };
}
const pyVal = v => Array.isArray(v) ? `[${v.map(pyVal).join(', ')}]` : v === null ? 'None' : v === true ? 'True' : v === false ? 'False' : typeof v === 'string' ? (v === 'nc' ? 'nc' : JSON.stringify(v)) : String(v);
function rowOf(g, n, i, index) {
  const f = n.from.map(id => id === INPUT ? -1 : !isHead(n) && !n.list && index[id] === i - 1 ? -1 : index[id]);
  return `[${M[n.module].kind === 'multi' || n.list ? `[${f.join(', ')}]` : f[0]}, ${n.repeats}, ${n.module}, [${n.args.map(pyVal).join(', ')}]]`;
}
function exportYAML(g) {
  const index = {}; g.nodes.forEach((n, i) => index[n.id] = i);
  const ev = evaluate(g), o = [];
  const order = [g.scale, ...Object.keys(g.scales).filter(k => k !== g.scale)];
  if (usesBench(g)) o.push('# Uses modules from bench_modules.py: import register before building or loading this model');
  o.push(`# ${g.name.replace(/[\r\n]/g, ' ')} | scale ${g.scale} | YOLOscope, for Ultralytics ${TARGET}`, '', `nc: ${g.nc} # number of classes`);
  if (g.activation) o.push(`activation: ${g.activation}`);
  if (g.end2end) o.push('end2end: True');
  if (g.regMax !== 16) o.push(`reg_max: ${g.regMax} # DFL bins`);
  for (const [k, v] of Object.entries(g.keep || {})) o.push(`${k}: ${JSON.stringify(v)}`);
  o.push(`scales: # [depth, width, max_channels]; the first scale is used unless the file name gives another`);
  for (const k of order) o.push(`  ${k}: [${g.scales[k].join(', ')}]`);
  const part = (title, list) => { o.push('', `${title}:`, '  # [from, repeats, module, args]'); list.forEach(n => { const i = index[n.id], r = ev.nodes[n.id]; o.push(`  - ${rowOf(g, n, i, index)} # ${i}${r.stride ? `, stride ${r.stride}` : ''}${n.note ? ` | ${n.note.replace(/[\r\n]+/g, ' ')}` : ''}`); }); };
  part('backbone', g.nodes.filter(n => n.section === 'backbone'));
  part('head', g.nodes.filter(n => n.section !== 'backbone'));
  return o.join('\n') + '\n';
}
/* Structure only, without internal ids: two graphs are the same model when this text is equal. */
function canonical(g) {
  const index = {}; g.nodes.forEach((n, i) => index[n.id] = i);
  return JSON.stringify([g.nc, g.scale, Object.entries(g.scales).sort(), g.activation, g.regMax, g.end2end, g.nodes.map(n => [n.module, n.args, n.repeats, n.section, n.from.map(f => f === INPUT ? -1 : index[f])])]);
}
const slug = s => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'variant';
function fileName(g) {
  const s = slug(g.name).replace(/^yolov?\d+[nslmx]?-?/, '') || 'bench';
  /* The "-bench" ending keeps the file apart from stock names such as yolov8n-p2.yaml, which Ultralytics would load instead. */
  return `${g.family ? g.family + g.scale + '-' : ''}${/(^|-)bench$/.test(s) ? s : s + '-bench'}.yaml`;
}
const saveProject = (g, extra = {}) => JSON.stringify({ schema: SCHEMA, version: SCHEMA_VERSION, ultralytics: TARGET, modules: ownModules(g), backbones: customBackbones(), measured: usedMeasured(g), ...extra, graph: g }, null, 1);
function loadProject(text) {
  let d; try { d = typeof text === 'string' ? JSON.parse(text) : text; } catch { throw new Error('This is not valid JSON.'); }
  if (!d || d.schema !== SCHEMA) throw new Error('This is not a Dissection Bench project file.');
  if (d.version > SCHEMA_VERSION) throw new Error('This project was saved by a newer version of YOLOscope.');
  const s = d.graph, bad = m => { throw new Error('The project file is damaged: ' + m); };
  if (!s || !Array.isArray(s.nodes) || !s.nodes.length) bad('it has no blocks.');
  if (!s.scales || !s.scales[s.scale] || Object.values(s.scales).some(v => !Array.isArray(v) || v.length !== 3 || v.some(x => typeof x !== 'number' || !(x > 0)))) bad('its scale is wrong.');
  if (!isInt(s.nc) || s.nc < 1 || !isInt(s.regMax) || s.regMax < 1) bad('its model settings are wrong.');
  for (const [k, m] of Object.entries(d.modules || {})) if (m && typeof m.code === 'string') defineModule(k, m);
  if (Array.isArray(d.backbones)) for (const b of d.backbones.slice(0, 50)) { try { defineBackbone(b); } catch { bad('a backbone saved in it is wrong.'); } }
  if (Array.isArray(d.measured)) for (const e of d.measured.slice(0, 400)) { try { defineMeasured(e); } catch { bad('a measured block saved in it is wrong.'); } }
  const seen = new Set([INPUT]); let max = -1, neck = false;
  const nodes = s.nodes.map((n, i) => {
    if (!n || typeof n.id !== 'string' || !/^n\d+$/.test(n.id) || seen.has(n.id)) bad(`block ${i} has a wrong id.`);
    if (!M[n.module]) bad(`block ${i} has an unknown module.`);
    if (!Array.isArray(n.from) || !n.from.length || n.from.some(f => !seen.has(f)) || (M[n.module].kind !== 'multi' && !M[n.module].measured && n.from.length !== 1)) bad(`block ${i} has wrong inputs.`);
    const plain = a => a === null || typeof a !== 'object' || (Array.isArray(a) && a.length < 50 && a.every(plain));
    if (!Array.isArray(n.args) || !n.args.every(plain) || !isInt(n.repeats)) bad(`block ${i} has wrong arguments.`);
    if (n.section === 'backbone' && neck) bad('backbone blocks appear after the neck.');
    if (n.section !== 'backbone') neck = true;
    seen.add(n.id); max = Math.max(max, +n.id.slice(1));
    return { id: n.id, module: n.module, args: n.args, repeats: n.repeats, from: n.from, section: n.section === 'backbone' ? 'backbone' : 'neck', note: String(n.note || ''), ...(['design', 'adapter'].includes(n.tag) ? { tag: n.tag } : {}), ...(typeof n.meas === 'string' ? { meas: n.meas } : {}), ...(n.list ? { list: true } : {}) };
  });
  if (!isHead(nodes[nodes.length - 1]) || nodes.filter(isHead).length !== 1) bad('the head must be the last block.');
  return { graph: { name: String(s.name || 'project'), family: /^yolov?\d+$/.test(s.family) ? s.family : '', scale: s.scale, nc: s.nc, scales: s.scales, activation: typeof s.activation === 'string' ? s.activation : null, regMax: s.regMax, end2end: !!s.end2end, ...(typeof s.task === 'string' && s.task !== 'detect' ? { task: s.task.slice(0, 20) } : {}), ...(s.keep && typeof s.keep === 'object' ? { keep: s.keep } : {}), nodes, next: max + 1 }, meta: d };
}
function verifyScript(g) {
  const e640 = evaluate(g, 640), f = fileName(g);
  const spec = { params: e640.params, fused_params: e640.fusedParams, gflops: +e640.gflops.toFixed(4), fused_gflops: +e640.fusedGflops.toFixed(4), strides: e640.strides, layer_params: g.nodes.map(n => e640.nodes[n.id].params), layer_shapes: g.nodes.slice(0, -1).map(n => e640.nodes[n.id].out) };
  return `"""Checks ${f} against the numbers shown by YOLOscope.

Run it in the folder that holds the YAML file:  python verify.py
Written for Ultralytics ${TARGET}. Exit code 0 means every check passed.
"""
import json
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

MODEL = Path(__file__).with_name("${f}")
EXPECTED = json.loads("""${JSON.stringify(spec)}""")

if ultralytics.__version__ != "${TARGET}":
    print(f"Note: YOLOscope targets ${TARGET}, this is {ultralytics.__version__}. Small differences can come from that.")

model = DetectionModel(str(MODEL), ch=3, verbose=False)
shapes, failed = {}, []
hooks = [m.register_forward_hook(lambda m, _, out: shapes.__setitem__(m.i, list(out.shape[1:]))) for m in model.model[:-1]]
model.eval()
with torch.no_grad():
    model(torch.zeros(1, 3, 640, 640))
for h in hooks:
    h.remove()


def check(name, got, want, tolerance=0.0):
    ok = got == want if not tolerance else abs(got - want) <= tolerance * max(abs(want), 1e-9)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got}" + ("" if ok else f"  (bench: {want})"))
    if not ok:
        failed.append(name)


count = lambda m: sum(p.numel() for p in m.parameters())
check("parameters", count(model), EXPECTED["params"])
check("strides", [float(s) for s in model.stride], [float(s) for s in EXPECTED["strides"]])
check("parameters per block", [int(m.np) for m in model.model], EXPECTED["layer_params"])
check("output shapes", [shapes[i] for i in sorted(shapes)], EXPECTED["layer_shapes"])
check("GFLOPs at 640", round(get_flops(model, 640), 4), EXPECTED["gflops"], 0.02)
model.fuse(verbose=False)
check("fused parameters", count(model), EXPECTED["fused_params"])
check("fused GFLOPs at 640", round(get_flops(model, 640), 4), EXPECTED["fused_gflops"], 0.02)
print("\\nAll checks passed." if not failed else f"\\n{len(failed)} check(s) failed: {', '.join(failed)}")
sys.exit(bool(failed))
`;
}

/* ---------- 8. Edits. Each takes a graph and returns a new one, or throws a readable error. ---------- */
function defaultSpec(g, module, sourceId, ev = evaluate(g)) {
  const c = sourceId === INPUT ? 3 : ev.nodes[sourceId]?.out?.[0], y = c ? unscale(g, c) : 256;
  const t = { Conv: [[y, 3, 1], 1], DWConv: [[y, 3, 1], 1], GhostConv: [[y, 3, 1], 1], SCDown: [[y, 3, 2], 1], RepConv: [[c || 64, c || 64, 3, 1], 1], C2f: [[y, true], 3], C3: [[y, true], 3], C3k2: [[y, false], 2], A2C2f: [[y, true, 1], 2], C2PSA: [[y], 2], SPPF: [[y, 5], 1], 'nn.Upsample': [[null, 2, 'nearest'], 1], 'nn.MaxPool2d': [[2, 2, 0], 1], Concat: [[1], 1], NeckFusion: [['window', 8, true, true], 1], ShuffleStage: [[y], 2] }[module] || (M[module]?.graph ? [[y, 9, (h => { let p = 1; while ((h / p) ** 4 > 4e6) p *= 2; return p; })((sourceId === INPUT ? ev.imgsz : ev.nodes[sourceId]?.out?.[1]) || 40)], 1] : null) || (M[module]?.bench ? [[], 1] : null);
  if (!t) throw new Error(`${module} cannot be inserted`);
  return { module, args: t[0], repeats: t[1] };
}
/* feed: which blocks read the new block instead of the old source: 'next' (main path only), 'all', or 'none' */
function insertChain(g0, afterId, specs, feed = 'next') {
  const g = clone(g0), i = afterId === INPUT ? -1 : at(g, afterId), next = g.nodes[i + 1];
  if (i >= 0 && isHead(g.nodes[i])) throw new Error('nothing can follow the head');
  const section = i < 0 ? 'backbone' : g.nodes[i].section, made = []; let prev = afterId;
  for (const s of specs) {
    const node = { id: newId(g), module: s.module, args: s.args.slice(), repeats: s.repeats, from: [prev, ...(s.also || [])], section, note: s.note || '' };
    if (M[s.module].kind !== 'multi' && node.from.length > 1) throw new Error(`${s.module} takes one input`);
    made.push(node); prev = node.id;
  }
  const old = g.nodes.filter(n => n.from.includes(afterId) && (feed === 'all' || (feed === 'next' && n === next)));
  old.forEach(n => n.from = n.from.map(f => f === afterId ? prev : f));
  g.nodes.splice(i + 1, 0, ...made);
  return { graph: g, ids: made.map(n => n.id) };
}
const insertAfter = (g, afterId, spec, feed) => insertChain(g, afterId, [spec], feed);
function removeNodes(g0, ids) {
  const g = clone(g0), set = new Set(ids);
  for (const id of ids) {
    const n = g.nodes[at(g, id)];
    if (isHead(n)) throw new Error(`${n.module} cannot be removed: every model needs its head`);
  }
  const through = id => { while (set.has(id)) id = g.nodes[at(g, id)].from[0]; return id; };
  for (const n of g.nodes) if (!set.has(n.id)) {
    n.from = n.from.map(through);
    if (isHead(n)) { n.from = [...new Set(n.from)].filter(f => f !== INPUT); if (!n.from.length) throw new Error('that would leave Detect without inputs'); }
  }
  g.nodes = g.nodes.filter(n => !set.has(n.id));
  if (!g.nodes.some(n => n.section === 'backbone')) throw new Error('the backbone needs at least one block');
  if (g.nodes.length < 2) throw new Error('the model needs at least one block before Detect');
  return { graph: g };
}
/* Consecutive blocks of one section that work at the same stride. */
function stageOf(g, id, ev = evaluate(g)) {
  const i = at(g, id), s = ev.nodes[id].stride, sec = sectionName(g.nodes[i]); let a = i, b = i;
  if (sec === 'head' || !s) return [id];
  const same = k => g.nodes[k] && sectionName(g.nodes[k]) === sec && ev.nodes[g.nodes[k].id].stride === s;
  while (same(a - 1)) a--; while (same(b + 1)) b++;
  return g.nodes.slice(a, b + 1).map(n => n.id);
}
function moveNodes(g0, ids, afterId, feed = 'next') {
  if (ids.includes(afterId)) throw new Error('choose a position outside the moved blocks');
  const src = ids.map(id => g0.nodes[at(g0, id)]), moved = clone({ n: src }).n;
  for (let k = 1; k < src.length; k++) if (at(g0, src[k].id) !== at(g0, src[k - 1].id) + 1) throw new Error('only neighbouring blocks can move together');
  const g = removeNodes(g0, ids).graph, i = afterId === INPUT ? -1 : at(g, afterId);
  if (i >= 0 && isHead(g.nodes[i])) throw new Error('nothing can follow the head');
  const own = new Set(ids), before = new Set([INPUT, ...g.nodes.slice(0, i + 1).map(n => n.id)]), next = g.nodes[i + 1], last = moved[moved.length - 1].id;
  moved.forEach((n, k) => {
    n.section = i < 0 ? 'backbone' : g.nodes[i].section;
    n.from = n.from.map((f, j) => k === 0 && j === 0 ? afterId : f);
    if (n.from.some(f => !own.has(f) && !before.has(f))) throw new Error(`${n.module} also reads a block that would come after its new position`);
  });
  g.nodes.filter(n => n.from.includes(afterId) && (feed === 'all' || (feed === 'next' && n === next))).forEach(n => n.from = n.from.map(f => f === afterId ? last : f));
  g.nodes.splice(i + 1, 0, ...moved);
  return { graph: g, ids };
}
function swapModule(g0, id, module, ev = evaluate(g0)) {
  const g = clone(g0), n = g.nodes[at(g, id)], old = M[n.module], def = M[module];
  if ((old.kind === 'multi' && !old.fuse) || (def.kind === 'multi' && !def.fuse)) throw new Error(`${n.module} cannot be swapped for ${module}, because they take different numbers of inputs`);
  const spec = defaultSpec(g, module, n.from[0], ev);
  const has = (d, k) => d.args.findIndex(a => a.key === k), o = k => { const i = has(old, k); return i < 0 ? undefined : i < n.args.length ? n.args[i] : old.args[i].def; };
  if (def.kind === 'base') {
    if (old.kind === 'base') spec.args[0] = n.args[0];
    for (const k of ['k', 's']) if (module !== 'SPPF' && n.module !== 'SPPF' && has(def, k) > 0 && o(k) !== undefined) { const i = has(def, k); while (spec.args.length < i) spec.args.push(def.args[spec.args.length].def); spec.args[i] = o(k); }
    if ((module === 'C2f' || module === 'C3') && typeof o('shortcut') === 'boolean' && old.repeat) spec.args[1] = o('shortcut');
    if (def.repeat && old.repeat) spec.repeats = n.repeats;
  }
  n.module = module; n.args = spec.args; n.repeats = spec.repeats; if (def.kind !== 'multi') n.from = n.from.slice(0, 1);
  return { graph: g, ids: [id] };
}
function patchNode(g0, id, patch) {
  const g = clone(g0), i = at(g, id), n = g.nodes[i];
  if (patch.arg) {
    const [k, v] = patch.arg, def = M[n.module].args; if (k < 0 || k >= def.length) throw new Error('unknown argument');
    while (n.args.length < k) n.args.push(def[n.args.length].def);
    n.args[k] = v;
    while (n.args.length > (M[n.module].need ?? 1) && n.args.length - 1 === k && k > 0 && n.args[k] === def[k].def && g0.nodes[i].args.length <= k) n.args.pop();
  }
  if ('repeats' in patch) { if (!isInt(patch.repeats) || patch.repeats < 1 || patch.repeats > 100) throw new Error('repeats must be a whole number from 1 to 100'); n.repeats = patch.repeats; }
  if ('note' in patch) n.note = String(patch.note).slice(0, 300);
  if (patch.from) {
    const ok = new Set(i ? g.nodes.slice(0, i).map(x => x.id) : [INPUT]);
    if (!patch.from.length) throw new Error('a block needs at least one input');
    if (M[n.module].kind !== 'multi' && patch.from.length !== 1) throw new Error(`${n.module} takes one input`);
    if (i && patch.from.includes(INPUT)) throw new Error('only block 0 can read the image');
    if (patch.from.some(f => !ok.has(f))) throw new Error('an input must come from an earlier block, otherwise the graph would loop');
    if (isHead(n) && new Set(patch.from).size !== patch.from.length) throw new Error('Detect already reads that block');
    n.from = patch.from.slice();
  }
  return { graph: g, ids: [id] };
}
const ACTIVATIONS = { SiLU: 'nn.SiLU()', ReLU: 'nn.ReLU()', LeakyReLU: 'nn.LeakyReLU(0.1)', Hardswish: 'nn.Hardswish()', GELU: 'nn.GELU()', Mish: 'nn.Mish()' };
const activationOf = g => (/nn\.(\w+)/.exec(g.activation || '') || [, 'SiLU'])[1];
function patchModel(g0, patch) {
  const g = clone(g0);
  if ('activation' in patch) { if (!ACTIVATIONS[patch.activation]) throw new Error('unknown activation'); g.activation = patch.activation === 'SiLU' ? null : ACTIVATIONS[patch.activation]; }
  if ('nc' in patch) { if (!isInt(patch.nc) || patch.nc < 1 || patch.nc > 10000) throw new Error('classes must be a whole number from 1 to 10000'); g.nc = patch.nc; }
  if ('scale' in patch) { if (!g.scales[patch.scale]) throw new Error('unknown scale'); g.scale = patch.scale; }
  if ('regMax' in patch) { if (!isInt(patch.regMax) || patch.regMax < 1 || patch.regMax > 64) throw new Error('box bins must be a whole number from 1 to 64'); g.regMax = patch.regMax; }
  if ('end2end' in patch) g.end2end = !!patch.end2end;
  if ('name' in patch) g.name = String(patch.name).slice(0, 80) || 'variant';
  return { graph: g };
}
/* Drops neck blocks that no longer lead to Detect. */
function prune(g) {
  for (let i = g.nodes.length - 2; i >= 0; i--) if (g.nodes[i].section !== 'backbone' && !consumers(g, g.nodes[i].id).length) g.nodes.splice(i, 1);
  return g;
}
function removeOutput(g0, sourceId) {
  const g = clone(g0), d = g.nodes[g.nodes.length - 1];
  if (!d.from.includes(sourceId)) throw new Error('Detect does not read that block');
  if (d.from.length < 2) throw new Error('Detect needs at least one output scale');
  d.from = d.from.filter(f => f !== sourceId);
  return { graph: prune(g) };
}
function addOutput(g0, sourceId, ev = evaluate(g0)) {
  const d = g0.nodes[g0.nodes.length - 1]; if (d.from.includes(sourceId)) throw new Error('Detect already reads that block');
  const from = [...d.from, sourceId].sort((a, b) => (ev.nodes[a]?.stride ?? 0) - (ev.nodes[b]?.stride ?? 0));
  return patchNode(g0, d.id, { from });
}
/* Same construction as the stock -p2 files: one more top-down step, then one more bottom-up step. */
function finerHead(g0) {
  const ev = evaluate(g0), det = g0.nodes[g0.nodes.length - 1], X = g0.nodes[at(g0, det.from[0])], s = ev.nodes[X.id].stride;
  if (!s || s <= 2 || !isInt(Math.log2(s))) throw new Error('there is no finer scale to add');
  const lateral = g0.nodes.filter(n => n.section === 'backbone' && ev.nodes[n.id].stride === s / 2).pop();
  if (!lateral) throw new Error(`the backbone has no block at stride ${s / 2} to read from`);
  /* The new blocks copy the nearest feature block, so attention or a plain layer placed on the output is not duplicated. */
  let T = X.module === 'A2C2f' ? { module: 'C3k2', args: [256, false], repeats: 2 } : X; while (T && M[T.module].cat !== 'csp') T = T.from[0] === INPUT ? null : g0.nodes[at(g0, T.from[0])];
  if (!T) T = { module: 'C2f', args: [256], repeats: 3 };
  const c = unscale(g0, ev.nodes[X.id].out[0]), half = Math.max(8, Math.round(c / 2)), args = v => [v, ...T.args.slice(1)];
  const { graph: g, ids } = insertChain(g0, X.id, [
    { module: 'nn.Upsample', args: [null, 2, 'nearest'], repeats: 1 }, { module: 'Concat', args: [1], repeats: 1, also: [lateral.id] },
    { module: T.module, args: args(half), repeats: T.repeats }, { module: 'Conv', args: [half, 3, 2], repeats: 1 },
    { module: 'Concat', args: [1], repeats: 1, also: [X.id] }, { module: T.module, args: args(c), repeats: T.repeats }], 'next');
  const d = g.nodes[g.nodes.length - 1]; d.from = [ids[2], ids[5], ...d.from.filter(f => f !== X.id && f !== ids[5])];
  return { graph: g, ids, stride: s / 2 };
}
/* Ready-made stages. */
function insertStage(g, afterId, kind) {
  const ev = evaluate(g), r = afterId === INPUT ? { out: [3], stride: 1 } : ev.nodes[afterId]; if (!r.out) throw new Error('fix the selected block first');
  const y = unscale(g, r.out[0]), last = g.nodes[g.nodes.length - 1], block = g.nodes.some(n => n.module === 'C3k2') ? (c => ({ module: 'C3k2', args: [c, false], repeats: 2 })) : (c => ({ module: 'C2f', args: [c, true], repeats: 3 }));
  if (kind === 'refine') return insertChain(g, afterId, [{ module: 'Conv', args: [y, 3, 1], repeats: 1 }, block(y)], 'next');
  if (kind === 'down') return insertChain(g, afterId, [{ module: 'Conv', args: [y * 2, 3, 2], repeats: 1 }, block(y * 2)], 'next');
  const lat = g.nodes.slice(0, at(g, afterId)).filter(n => n.section === 'backbone' && ev.nodes[n.id].stride === r.stride / 2).pop();
  if (!lat) throw new Error('there is no earlier backbone block at the next finer scale');
  return insertChain(g, afterId, [{ module: 'nn.Upsample', args: [null, 2, 'nearest'], repeats: 1 }, { module: 'Concat', args: [1], repeats: 1, also: [lat.id] }, block(Math.max(8, Math.round(y / 2)))], 'next');
}

/* ---------- 8b. Neck laboratory ---------- */
/* The feature maps available at a place in the network, the position for new blocks, and who reads each map afterwards.
   backbone = maps entering the neck; neck = after the top-down path, so the rest of the neck profits; head = just before Detect. */
const PLACES = { backbone: 'Backbone maps entering the neck', neck: 'Inside the neck, after the top-down path', head: 'Neck outputs, just before Detect' };
function pyramid(g, place, ev = evaluate(g)) {
  const last = g.nodes.length - 1, det = g.nodes[last], end = place === 'head' ? last - 1 : place === 'neck' ? at(g, det.from[0]) : g.nodes.reduce((k, n, i) => n.section === 'backbone' ? i : k, 0);
  if (place === 'neck' && g.nodes[end].section === 'backbone') throw new Error('this network has no top-down neck path');
  const by = {}; for (let i = 0; i <= end; i++) { const n = g.nodes[i], s = ev.nodes[n.id].stride, readers = g.nodes.filter((x, k) => k > end && x.from.includes(n.id)); if (!s || !readers.length || (place === 'head' && !det.from.includes(n.id))) continue; by[s] = { stride: s, id: n.id, readers: readers.map(x => x.id) }; }
  return { after: g.nodes[end].id, maps: Object.values(by).sort((a, b) => a.stride - b.stride) };
}
function applyDesign(g0, d) {
  const ev = evaluate(g0); if (!ev.ok) throw new Error('fix the network first'); if (!M[d.module] || M[d.module].kind === 'base') throw new Error('choose a module');
  const { after, maps } = pyramid(g0, d.place, ev), use = maps.filter(m => d.levels.includes(m.stride)); if (!use.length) throw new Error(`choose at least one scale. Available here: ${maps.map(m => 'P' + Math.log2(m.stride)).join(', ')}`);
  const g = clone(g0), i = at(g, after), sec = g.nodes[i].section, multi = M[d.module].kind === 'multi', ids = [];
  use.forEach((m, j) => {
    const k = maps.indexOf(m), src = []; if (multi) { if (d.direction !== 'up' && d.direction !== 'none' && maps[k + 1]) src.push(maps[k + 1].id); if (d.direction !== 'down' && d.direction !== 'none' && maps[k - 1]) src.push(maps[k - 1].id); }
    const args = d.module === 'NeckFusion' ? [d.pattern, d.window, d.cross, d.gate] : (d.args || []).slice(), node = { id: newId(g), module: d.module, args, repeats: 1, from: [m.id, ...src], section: sec, note: `${d.module} on P${Math.log2(m.stride)}`, tag: 'design' };
    g.nodes.splice(i + 1 + j, 0, node); ids.push(node.id); const R = new Set(m.readers); g.nodes.forEach(n => { if (R.has(n.id)) n.from = n.from.map(f => f === m.id ? node.id : f); });
  });
  return { graph: g, ids };
}
const designCost = (g, ev) => g.nodes.reduce((t, n) => n.tag === 'design' ? { params: t.params + ev.nodes[n.id].params, gflops: t.gflops + ev.nodes[n.id].gflops } : t, { params: 0, gflops: 0 });
/* Everything a reviewer is likely to ask for, each changed in one respect from the proposed design. */
function ablationSet(g0, d) {
  const own = d.module !== 'NeckFusion', multi = M[d.module].kind === 'multi', what = own ? d.module : 'the neck module', out = [], add = (key, name, factor, why, x) => { try { const graph = x ? applyDesign(g0, { ...d, ...x }).graph : clone(g0); const e = evaluate(graph); if (!e.ok || out.some(o => canonical(o.graph) === canonical(graph))) return; out.push({ key, name, factor, hypothesis: why, graph, design: x ? { ...d, ...x } : null }); } catch { } };
  add('baseline', 'Baseline', 'without the module', `Without ${what}, small defects are detected less well, so AP_S is lower than in the proposed network.`, null);
  add('proposed', 'Proposed', '', `Adding ${what} raises AP_S more than its extra cost would by itself.`, {});
  if (!own) {
    const rich = applyDesign(g0, d).graph.nodes.some(n => n.tag === 'design' && n.from.length > 1);
    if (d.cross && rich) add('no-cross', 'No cross-scale path', 'cross-scale path off', 'If the gain comes from other scales, removing the cross-scale path lowers AP_S.', { cross: false });
    if (d.pattern !== 'conv') add('no-attention', 'No attention', `${d.pattern} attention replaced by a convolution`, 'If comparing cells matters, a plain convolution of similar cost gives a lower AP_S.', { pattern: 'conv' });
    if (d.gate) add('no-gate', 'No background gate', 'background gate off', 'If the gate suppresses background, removing it lowers precision on busy boards.', { gate: false });
  }
  for (const [m, t] of [['SEAttn', 'SE'], ['ECAAttn', 'ECA'], ['CBAMAttn', 'CBAM'], ['CoordAttn', 'CA']]) if (m !== d.module) add('swap-' + t.toLowerCase(), `${t} in the same slots`, `module replaced by ${t}`, `If the mechanism matters, ${t} in the same place gives a smaller gain.`, { module: m });
  for (const p of Object.keys(PLACES)) if (p !== d.place) add('place-' + p, { backbone: 'Placed in the backbone', neck: 'Placed inside the neck', head: 'Placed before Detect' }[p], `placement: ${p}`, `If the chosen place is right, the same module in the ${p} gives a lower AP_S.`, { place: p });
  if (multi && d.direction === 'both' && (own || d.cross)) { add('down', 'Reads coarser maps only', 'direction: top-down only', 'If fine detail also helps coarse maps, top-down alone gives less.', { direction: 'down' }); add('up', 'Reads finer maps only', 'direction: bottom-up only', 'If meaning from coarse maps helps small defects, bottom-up alone gives a lower AP_S.', { direction: 'up' }); }
  if (!own && d.pattern === 'window') { const w = d.window === 4 ? 8 : 4; add('window', `Window ${w}`, `window size ${w}`, 'If defects need only near surroundings, a different window changes little.', { window: w }); }
  return out;
}

/* ---------- 8c. Adapters ---------- */
/* One repair for the first problem of a block: resize a Concat input, match channels, or sort the Detect inputs. */
function repair(g0, id) {
  const ev = evaluate(g0), n = g0.nodes[at(g0, id)], shape = f => f === INPUT ? [3, ev.imgsz, ev.imgsz] : ev.nodes[f].out;
  if (!ev.nodes[id].errors.length) throw new Error('this block has no problem'); if (n.from.some(f => !shape(f))) throw new Error('fix the block before it first');
  if (n.module === 'Concat' || M[n.module].fuse) {
    const g = clone(g0), t = shape(n.from[0]), made = []; let added = false;
    g.nodes[at(g, id)].from = n.from.map(f => {
      const [c, h] = shape(f); if (h === t[1]) return f; const up = h < t[1], k = up ? t[1] / h : h / t[1]; if (!isInt(Math.log2(k))) throw new Error('the sizes differ by an odd factor, so no simple adapter fits');
      let prev = f; const mk = (module, args) => { const x = { id: newId(g), module, args, repeats: 1, from: [prev], section: n.section === 'backbone' ? 'backbone' : 'neck', note: 'Adapter', tag: 'adapter' }; made.push(x); prev = x.id; added = true; };
      if (up) mk('nn.Upsample', [null, k, 'nearest']); else for (let j = 0; j < Math.log2(k); j++) mk('Conv', [unscale(g, c), 3, 2]); return prev;
    });
    if (!added) throw new Error('no simple adapter fits here'); g.nodes.splice(at(g, id), 0, ...made); return { graph: g, ids: [id] };
  }
  const c = shape(n.from[0])[0];
  if (n.module === 'C2PSA') return patchNode(g0, id, { arg: [0, unscale(g0, c)] });
  if (n.module === 'RepConv') { const g = clone(g0), x = g.nodes[at(g, id)]; x.args[0] = x.args[1] = c; return { graph: g, ids: [id] }; }
  if (n.module === 'Detect') return patchNode(g0, id, { from: n.from.slice().sort((a, b) => ev.nodes[a].stride - ev.nodes[b].stride) });
  throw new Error('there is no automatic repair for this');
}
function repairAll(g) { let k = 0; for (; k < 12; k++) { const e = evaluate(g); if (e.ok) return { graph: g, steps: k }; const bad = g.nodes.find(n => e.nodes[n.id].errors.length); if (!bad) break; g = repair(g, bad.id).graph; } throw new Error('adapters alone cannot repair this'); }

/* ---------- 8d. Comparing two networks ---------- */
/* Longest common run of blocks; blocks left over in the same gap are paired as "changed". */
function align(a, b) {
  const key = n => n.module + JSON.stringify(n.args) + n.repeats, A1 = a.nodes, B1 = b.nodes, n = A1.length, m = B1.length, T = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) T[i][j] = key(A1[i]) === key(B1[j]) ? T[i + 1][j + 1] + 1 : Math.max(T[i + 1][j], T[i][j + 1]);
  const same = [], changed = [], removed = [], added = []; let i = 0, j = 0, ga = [], gb = [];
  const flush = () => { for (const x of ga) { const k = gb.findIndex(y => B1[y].module === A1[x].module); const q = k >= 0 ? k : ga.length === gb.length + changed.filter(c => ga.includes(c[0])).length ? 0 : -1; if (q >= 0 && gb.length) { changed.push([x, gb[q]]); gb.splice(q, 1); } else removed.push(x); } added.push(...gb); ga = []; gb = []; };
  while (i < n || j < m) { if (i < n && j < m && key(A1[i]) === key(B1[j]) && T[i][j] === T[i + 1][j + 1] + 1) { flush(); same.push([i++, j++]); } else if (j < m && (i >= n || T[i][j + 1] >= T[i + 1][j])) gb.push(j++); else ga.push(i++); }
  flush(); const map = Object.fromEntries([...same, ...changed].map(([x, y]) => [A1[x].id, B1[y].id])), rewired = [...same, ...changed].filter(([x, y]) => A1[x].from.map(f => map[f] ?? f).join() !== B1[y].from.join());
  const settings = [['activation', activationOf(a), activationOf(b)], ['box bins', a.regMax, b.regMax], ['end-to-end head', a.end2end, b.end2end], ['scale', a.scale, b.scale], ['classes', a.nc, b.nc]].filter(x => x[1] !== x[2]);
  return { same, changed, removed, added, rewired, settings };
}
/* For each block: the block of the stock model whose pretrained weights belong to it, or null. */
function weightsFrom(g) {
  if (!BASE[g.family] || !/^[nslmx]$/.test(g.scale)) return { file: null, map: g.nodes.map(() => null) };
  const stock = baseline(g.family, g.scale, g.nc), d = align(stock, g), map = g.nodes.map(() => null); d.same.forEach(([a, b]) => { map[b] = a; }); d.changed.forEach(([a, b]) => { if (stock.nodes[a].module === g.nodes[b].module) map[b] = a; });
  return { file: `${g.family}${g.scale}.pt`, map };
}
const modelInfo = (g, extra = {}) => { const e = evaluate(g, 640), w = weightsFrom(g); return { ...extra, name: g.name, activation: activationOf(g), ultralytics: TARGET, pretrained: w.file, weights_from: w.map, expected: { costs_known: !e.unknown, params: e.params, gflops: +e.gflops.toFixed(6), strides: e.strides, layer_params: g.nodes.map(n => e.nodes[n.id].params), layer_shapes: g.nodes.slice(0, -1).map(n => e.nodes[n.id].maps || (e.nodes[n.id].vector ? e.nodes[n.id].out.slice(0, 1) : e.nodes[n.id].out)) } }; };

/* ---------- 9. Undo history ---------- */
class History {
  constructor(g) { this.reset(g); }
  reset(g) { this.graph = g; this.past = []; this.future = []; }
  do(label, g) { if (canonical(g) === canonical(this.graph) && JSON.stringify(g) === JSON.stringify(this.graph)) return false; this.past.push({ label, graph: this.graph }); if (this.past.length > 300) this.past.shift(); this.future = []; this.graph = g; return true; }
  undo() { const c = this.past.pop(); if (!c) return null; this.future.push({ label: c.label, graph: this.graph }); this.graph = c.graph; return c.label; }
  redo() { const c = this.future.pop(); if (!c) return null; this.past.push({ label: c.label, graph: this.graph }); this.graph = c.graph; return c.label; }
}

/* ---------- 10. Baselines (structure from the Ultralytics model files, AGPL-3.0) ---------- */
const V8 = 'nc: 80\nscales:\n  n: [0.33, 0.25, 1024]\n  s: [0.33, 0.50, 1024]\n  m: [0.67, 0.75, 768]\n  l: [1.00, 1.00, 512]\n  x: [1.00, 1.25, 512]\n';
const V11 = 'nc: 80\nscales:\n  n: [0.50, 0.25, 1024]\n  s: [0.50, 0.50, 1024]\n  m: [0.50, 1.00, 512]\n  l: [1.00, 1.00, 512]\n  x: [1.00, 1.50, 512]\n';
const rows = (name, list) => `${name}:\n${list.map(r => `  - ${r}\n`).join('')}`;
const UP = '[-1, 1, nn.Upsample, [None, 2, "nearest"]]', cat = k => `[[-1, ${k}], 1, Concat, [1]]`, down = c => `[-1, 1, Conv, [${c}, 3, 2]]`;
const back8 = rows('backbone', [down(64), down(128), '[-1, 3, C2f, [128, True]]', down(256), '[-1, 6, C2f, [256, True]]', down(512), '[-1, 6, C2f, [512, True]]', down(1024), '[-1, 3, C2f, [1024, True]]', '[-1, 1, SPPF, [1024, 5]]']);
const back11 = sppf => rows('backbone', [down(64), down(128), '[-1, 2, C3k2, [256, False, 0.25]]', down(256), '[-1, 2, C3k2, [512, False, 0.25]]', down(512), '[-1, 2, C3k2, [512, True]]', down(1024), '[-1, 2, C3k2, [1024, True]]', sppf, '[-1, 2, C2PSA, [1024]]']);
const f8 = c => `[-1, 3, C2f, [${c}]]`, f11 = (c, k) => `[-1, 2, C3k2, [${c}, ${k}]]`;
const a12 = c => `[-1, 2, A2C2f, [${c}, False, -1]]`;
const BASE = {
  yolov8: { label: 'YOLOv8', yaml: V8 + back8 + rows('head', [UP, cat(6), f8(512), UP, cat(4), f8(256), down(256), cat(12), f8(512), down(512), cat(9), f8(1024), '[[15, 18, 21], 1, Detect, [nc]]']) },
  'yolov8-p2': { label: 'YOLOv8-P2', yaml: V8 + back8 + rows('head', [UP, cat(6), f8(512), UP, cat(4), f8(256), UP, cat(2), f8(128), down(128), cat(15), f8(256), down(256), cat(12), f8(512), down(512), cat(9), f8(1024), '[[18, 21, 24, 27], 1, Detect, [nc]]']) },
  yolo11: { label: 'YOLO11', yaml: V11 + back11('[-1, 1, SPPF, [1024, 5]]') + rows('head', [UP, cat(6), f11(512, 'False'), UP, cat(4), f11(256, 'False'), down(256), cat(13), f11(512, 'False'), down(512), cat(10), f11(1024, 'True'), '[[16, 19, 22], 1, Detect, [nc]]']) },
  yolo12: { label: 'YOLO12', yaml: V11 + rows('backbone', [down(64), down(128), '[-1, 2, C3k2, [256, False, 0.25]]', down(256), '[-1, 2, C3k2, [512, False, 0.25]]', down(512), '[-1, 4, A2C2f, [512, True, 4]]', down(1024), '[-1, 4, A2C2f, [1024, True, 1]]']) + rows('head', [UP, cat(6), a12(512), UP, cat(4), a12(256), down(256), cat(11), a12(512), down(512), cat(8), f11(1024, 'True'), '[[14, 17, 20], 1, Detect, [nc]]']) },
  yolo26: { label: 'YOLO26', yaml: 'end2end: True\nreg_max: 1\n' + V11 + back11('[-1, 1, SPPF, [1024, 5, 3, True]]') + rows('head', [UP, cat(6), f11(512, 'True'), UP, cat(4), f11(256, 'True'), down(256), cat(13), f11(512, 'True'), down(512), cat(10), '[-1, 1, C3k2, [1024, True, 0.5, True]]', '[[16, 19, 22], 1, Detect, [nc]]']) }
};
function baseline(key, scale = 'n', nc = 6) {
  const b = BASE[key]; if (!b) throw new Error('unknown baseline');
  const g = importYAML(b.yaml, { scale, name: b.label.replace(/\d+/, d => d + scale), family: key.split('-')[0] }).graph; g.nc = nc; return g;
}

/* ---------- 11. Random edits, used by the tests ---------- */
function rng(seed) { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function randomEdit(g, R) {
  const pick = a => a[Math.floor(R() * a.length)], feat = g.nodes.filter(n => M[n.module].kind !== 'multi'), body = g.nodes.slice(0, -1), n = pick(feat), mods = Object.keys(M).filter(m => M[m].kind !== 'multi' && !M[m].own && !M[m].hidden), feed = pick(['next', 'all']);
  const t = Math.floor(R() * 11);
  if (t === 0) return ['swap', swapModule(g, n.id, pick(mods)).graph];
  if (t === 1) { const a = pick(body); return ['insert', insertAfter(g, a.id, defaultSpec(g, pick(mods), a.id), feed).graph]; }
  if (t === 2) return ['delete', removeNodes(g, [pick(body).id]).graph];
  if (t === 3) return ['repeats', patchNode(g, n.id, { repeats: 1 + Math.floor(R() * 7) }).graph];
  if (t === 4 && M[n.module].kind === 'base') return ['channels', patchNode(g, n.id, { arg: [0, pick([32, 64, 96, 128, 192, 256, 384, 512, 768, 1024])] }).graph];
  if (t === 5) return ['move', moveNodes(g, [n.id], pick(body).id, feed).graph];
  if (t === 6) return ['output off', removeOutput(g, pick(g.nodes[g.nodes.length - 1].from)).graph];
  if (t === 7) return ['finer head', finerHead(g).graph];
  if (t === 8) return ['scale', patchModel(g, { scale: pick(Object.keys(g.scales)) }).graph];
  if (t === 9) return ['stage', insertStage(g, pick(body).id, pick(['refine', 'down', 'up'])).graph];
  if (t === 10) { const i = Math.floor(R() * M[n.module].args.length), s = M[n.module].args[i] || { type: '', key: 'c1' }, v = { int: pick([1, 2, 3, 5]), bool: R() < .5, float: pick([.25, .5, 1]), intnull: pick([null, 1]), mode: pick(['nearest', 'bilinear']) }[s.type]; if (s.key !== 'c2' && s.key !== 'c1' && v !== undefined) return ['argument', patchNode(g, n.id, { arg: [i, v] }).graph]; }
  if (R() < .35) return ['design', applyDesign(g, { module: pick(['NeckFusion', 'NeckFusion', 'SEAttn', 'ECAAttn', 'CBAMAttn', 'CoordAttn']), place: pick(['backbone', 'neck', 'head']), levels: [8, 16, 32].filter(() => R() < .7), direction: pick(['both', 'down', 'up', 'none']), pattern: pick(PATTERNS), window: pick([4, 7, 8]), cross: R() < .8, gate: R() < .7 }).graph];
  const c = pick(g.nodes.slice(1)); return ['rewire', patchNode(g, c.id, { from: c.from.map((f, i) => i ? pick(g.nodes.slice(0, at(g, c.id))).id : f === INPUT ? g.nodes[0].id : f) }).graph];
}

/* ---------- 12. Acceptance tests ---------- */
const REF = [
  ['yolov8', 80, 3157200, 8.86, 3151904, 8.74], ['yolov8', 6, 3012018, 8.20, 3006818, 8.09], ['yolov8-p2', 80, 3354144, 17.43, 3348240, 17.23], ['yolov8-p2', 6, 2927352, 12.36, 2921832, 12.19],
  ['yolo12', 80, 2602288, 7.63, 2590824, 7.47], ['yolo12', 6, 2569218, 7.47, 2557898, 7.31],
  ['yolo11', 80, 2624080, 6.67, 2616248, 6.54], ['yolo11', 6, 2591010, 6.50, 2583322, 6.38], ['yolo26', 80, 2572280, 6.24, 2408932, 5.48], ['yolo26', 6, 2506140, 5.90, 2376006, 5.32]];
const LAYERS = [464, 4672, 7360, 18560, 49664, 73984, 197632, 295424, 460288, 164608, 0, 0, 148224, 0, 0, 37248, 36992, 0, 123648, 147712, 0, 493056, 897664];
function runTests() {
  const out = [], T = (group, name, fn) => { const t = { group, name }; try { t.detail = fn(); t.ok = true; } catch (e) { t.ok = false; t.detail = e.message; } out.push(t); };
  const eq = (a, b, what) => { if (a !== b) throw new Error(`${what}: got ${a}, expected ${b}`); }, near = (a, b, what) => { if (Math.abs(a - b) > .02 * b) throw new Error(`${what}: got ${a.toFixed(2)}, expected ${b}`); }, N = x => x.toLocaleString('en-US');
  for (const [k, nc, p, f, fp, ff] of REF) T('Baselines', `${baseline(k).name}, ${nc} classes`, () => {
    const e = evaluate(baseline(k, 'n', nc)); eq(e.params, p, 'params'); near(e.gflops, f, 'GFLOPs'); eq(e.fusedParams, fp, 'fused params'); near(e.fusedGflops, ff, 'fused GFLOPs');
    return `${N(e.params)} params, ${e.gflops.toFixed(2)} GFLOPs; fused ${N(e.fusedParams)}, ${e.fusedGflops.toFixed(2)}`;
  });
  T('Baselines', 'YOLOv8n without the P5 output, 6 classes', () => { let g = baseline('yolov8'); g = removeOutput(g, g.nodes[21].id).graph; const e = evaluate(g); eq(e.params, 1997548, 'params'); near(e.gflops, 7.38, 'GFLOPs'); return `${N(e.params)} params, ${e.gflops.toFixed(2)} GFLOPs, strides ${e.strides.join(', ')}`; });
  T('Block by block', 'Parameters of all 23 YOLOv8n blocks', () => { const g = baseline('yolov8', 'n', 80), e = evaluate(g); g.nodes.forEach((n, i) => eq(e.nodes[n.id].params, LAYERS[i], `block ${i}`)); return 'all 23 equal'; });
  T('Block by block', 'Receptive field of YOLOv8n blocks 2, 4, 6, 8, 9', () => { const g = baseline('yolov8'), e = evaluate(g); [[2, 23], [4, 95], [6, 239], [8, 399], [9, 783]].forEach(([i, v]) => eq(e.nodes[g.nodes[i].id].rf, v, `block ${i}`)); return '23, 95, 239, 399, 783 pixels'; });
  T('Block by block', 'Inner layers add up to every block, in all families', () => {
    let blocks = 0, layers = 0; const leaves = L => L.flatMap(o => o.kids ? leaves(o.kids) : [o]);
    for (const k in BASE) { const g = baseline(k), e = evaluate(g); for (const n of g.nodes) { const t = interior(g, n.id, e), l = leaves(t.ops), r = e.nodes[n.id]; eq(l.reduce((s, o) => s + o.p, 0), r.params, `${k} block ${r.i} params`); if (Math.abs(l.reduce((s, o) => s + o.m, 0) * 2 / 1e9 - r.gflops) > 1e-9) throw new Error(`${k} block ${r.i} GFLOPs differ`); if (n.module !== 'Detect') { const z = t.ops[t.ops.length - 1]; eq(z.out.join(), r.out.join(), `${k} block ${r.i} output`); eq(z.rf, r.rf, `${k} block ${r.i} receptive field`); } blocks++; layers += l.length; } } return `${layers} inner layers in ${blocks} blocks`;
  });
  T('Editing', 'Adding a P2 head to YOLOv8n gives the stock P2 model', () => { eq(canonical(finerHead(baseline('yolov8')).graph), canonical(baseline('yolov8-p2')), 'graph'); return 'identical graph'; });
  T('Editing', 'A P2 head can be added when attention sits on the finest output', () => { let g = baseline('yolov8'); g = insertAfter(g, g.nodes[15].id, defaultSpec(g, 'C2PSA', g.nodes[15].id), 'all').graph; g = finerHead(g).graph; const e = evaluate(g); if (!e.ok) throw new Error(e.order.flatMap(i => e.nodes[i].errors)[0]); eq(e.strides.join(), '4,8,16,32', 'strides'); return 'strides 4, 8, 16, 32'; });
  T('Editing', 'Import, export and import again gives the same graph', () => { for (const k in BASE) for (const s of 'nsmlx') { const g = baseline(k, s); eq(canonical(importYAML(exportYAML(g), { scale: s }).graph), canonical(g), k + s); } return `${Object.keys(BASE).length} families at 5 scales`; });
  T('Editing', 'Inserting a block before a skip source keeps the skip', () => {
    const g = baseline('yolov8'), src = g.nodes[4].id, cat = g.nodes[14].id, h = insertAfter(g, g.nodes[3].id, defaultSpec(g, 'Conv', g.nodes[3].id)).graph, c = h.nodes.find(n => n.id === cat);
    if (!c.from.includes(src)) throw new Error('the skip lost its source'); eq(at(h, src), 5, 'new position of the source'); if (!exportYAML(h).includes('[[-1, 5], 1, Concat, [1]]')) throw new Error('the export uses the old number'); return 'source moved from 4 to 5, and the skip followed';
  });
  T('Editing', '50 random edits, then 50 undos', () => {
    let total = 0; for (let seed = 1; seed <= 5; seed++) { const R = rng(seed), h = new History(baseline('yolov8')), start = JSON.stringify(h.graph); let n = 0, guard = 0; while (n < 50 && guard++ < 2000) { try { const [l, g] = randomEdit(h.graph, R); if (g.nodes.length < 120 && h.do(l, g)) n++; } catch { } } eq(n, 50, 'edits made'); const end = JSON.stringify(h.graph); for (let i = 0; i < 50; i++) h.undo(); eq(JSON.stringify(h.graph), start, 'after undo'); for (let i = 0; i < 50; i++) h.redo(); eq(JSON.stringify(h.graph), end, 'after redo'); total += n; } return `${total} edits in 5 runs restored exactly, and redone exactly`;
  });
  T('Neck modules', 'Every generated ablation fits, in all families', () => { let k = 0; for (const b in BASE) for (const place in PLACES) { const set = ablationSet(baseline(b), { module: 'NeckFusion', place, levels: [8, 16, 32], direction: 'both', pattern: 'window', window: 8, cross: true, gate: true }); if (set.length < 14) throw new Error(`${b}, ${place}: only ${set.length} variants`); k += set.length; } return `${k} networks`; });
  T('Neck modules', 'Inserting a module keeps every original block', () => { const g = baseline('yolov8'), h = applyDesign(g, { module: 'NeckFusion', place: 'neck', levels: [8, 16], direction: 'both', pattern: 'window', window: 8, cross: true, gate: true }).graph, d = align(g, h); eq(d.same.length, 23, 'kept blocks'); eq(d.added.length, 2, 'added blocks'); eq(weightsFrom(h).map.filter(x => x !== null).length, 23, 'blocks with pretrained weights'); eq(weightsFrom(h).map[24], 22, 'source of the Detect weights'); return '23 kept, 2 added, all 23 keep their pretrained weights'; });
  T('Neck modules', 'Adapters repair a wrong size', () => { let g = baseline('yolov8'); g = patchNode(g, g.nodes[14].id, { from: [g.nodes[13].id, g.nodes[6].id] }).graph; if (evaluate(g).ok) throw new Error('the broken network was accepted'); const x = repairAll(g); if (!evaluate(x.graph).ok) throw new Error('still broken'); return `${x.steps} repair, ${x.graph.nodes.filter(n => n.tag === 'adapter').length} adapter`; });
  T('New blocks', 'Shuffle and graph blocks match PyTorch', () => {
    const ref = { ShuffleStage: [17472, 2], GCNStage: [25088, 1], SAGEStage: [29184, 1], GATStage: [25217, 1], GraphFormerStage: [33536, 1] };
    for (const k in ref) { const g = clone(baseline('yolov8')), n = g.nodes[15]; n.module = k; n.repeats = ref[k][1] * 3; n.args = k === 'ShuffleStage' ? [256] : [256, 9, 2]; const e = evaluate(g); if (!e.ok) throw new Error(`${k} does not fit`); eq(e.nodes[n.id].params, ref[k][0], k); } return '5 blocks';
  });
  T('Outside backbones', 'ResNet, MobileNet, EfficientNet and ConvNeXt in place of the YOLOv8n backbone match PyTorch', () => {
    const want = { resnet18: 13330594, resnet50: 28539042, mobilenet_v3_large: 5661522, efficientnet_b0: 7219678, convnext_tiny: 30288322 }, base = baseline('yolov8');
    for (const [name, p] of Object.entries(want)) { const g = replaceBackbone(base, backboneKey('torchvision', name)).graph, v = evaluate(g); if (!v.ok) throw new Error(`${name} does not fit`); eq(v.params, p, name); eq(v.strides.join(), '8,16,32', 'strides'); eq(g.nodes.length, 18, 'blocks'); eq(g.nodes[4].module, 'SPPF', 'kept block');
      const back = importYAML(exportYAML(g), { filename: fileName(g), name: g.name }).graph; eq(canonical(back), canonical(g), 'YAML round trip'); eq(canonical(loadProject(saveProject(g)).graph), canonical(g), 'project round trip');
      const again = replaceBackbone(g, backboneKey('torchvision', 'resnet18')).graph; eq(evaluate(again).params, want.resnet18, 'replaced twice'); }
    const p2 = evaluate(replaceBackbone(baseline('yolov8-p2'), 'torchvision/resnet50').graph); eq(p2.params, 28461544, 'P2 head'); eq(p2.strides.join(), '4,8,16,32', 'P2 strides');
    let refused = 0; for (const bad of ['{}', '{"schema":"bench-backbone","kind":"torchvision","name":"x y","input":640,"outputs":[]}', 'no json']) { try { defineBackbone(bad); } catch { refused++; } } eq(refused, 3, 'wrong files refused');
    const g = replaceBackbone(base, 'torchvision/resnet18').graph; g.nodes[1].args = [99, 0]; if (evaluate(g).ok) throw new Error('a wrong channel count was accepted');
    return `5 backbones, as measured with Ultralytics ${TARGET}; ResNet-50: ${N(want.resnet50)} params`;
  });
  if (typeof Fusion !== 'undefined') T('Layer fusion', 'Merged layers give the same output', () => {
    const g = baseline('yolov8'), L = Fusion.layers(g, g.nodes[1].id), v = Fusion.verdict(L, 0, 1); if (v.algebra !== 'yes' || !(v.check.error < 1e-10)) throw new Error('Conv and batch norm'); eq(v.after.p, 32 * 16 * 9 + 32, 'merged parameters'); const w = Fusion.verdict(L, 1, 2); if (w.algebra !== 'no') throw new Error('an activation was merged'); return `error ${v.check.error.toExponential(0)}`;
  });
  if (typeof Score !== 'undefined') T('Scoring', 'AP follows the rule of pycocotools', () => {
    const g = [{ img: 'a', cls: 0, x0: 0, y0: 0, x1: 10, y1: 10 }, { img: 'a', cls: 0, x0: 20, y0: 0, x1: 30, y1: 10 }], d = [{ img: 'a', cls: 0, score: .9, x0: 0, y0: 0, x1: 10, y1: 10 }, { img: 'a', cls: 0, score: .8, x0: 50, y0: 50, x1: 60, y1: 60 }, { img: 'a', cls: 0, score: .7, x0: 20, y0: 0, x1: 30, y1: 6 }], r = Score.evaluate(g, d);
    if (Math.abs(r.mAP[0] - (51 + 50 * 2 / 3) / 101) > 1e-9 || Math.abs(r.mAP[5] - 51 / 101) > 1e-9 || r.found !== 1 || r.placement !== .5) throw new Error(`AP50 ${r.mAP[0]}, AP75 ${r.mAP[5]}`); const w = Score.welch([.500, .503, .498, .501, .497], [.502, .501, .503, .502, .502]); if (Math.abs(w.p - .108855826) > 1e-6) throw new Error(`Welch p ${w.p}`); return `AP50 ${r.mAP[0].toFixed(3)}, AP75 ${r.mAP[5].toFixed(3)}`;
  });
  T('Safety', 'Broken files give a clear message and change nothing', () => {
    const g = baseline('yolov8'), before = JSON.stringify(g), cases = ['', 'nc: [80', 'nc: 80\nbackbone: []', V8 + 'backbone:\n  - [-1, 1, Nope, [64]]\nhead:\n  - [[0], 1, Detect, [nc]]', V8 + 'backbone:\n  - [-1, 1, Conv, [64, 3, 2]]\nhead:\n  - [[7], 1, Detect, [nc]]', V8 + 'backbone:\n  - [-1, 1, Conv]\nhead:\n  - [[0], 1, Detect, [nc]]', 'just text', '{"a": 1}'];
    cases.forEach((c, i) => { let msg = null; try { importYAML(c); } catch (e) { msg = e.message; } if (!msg || /undefined|not a function|Cannot read/.test(msg)) throw new Error(`case ${i + 1}: ${msg || 'was accepted'}`); }); eq(JSON.stringify(g), before, 'graph'); return `${cases.length} broken files refused`;
  });
  T('Safety', 'Loops, wrong sizes, wrong scale order and stray image links are caught', () => {
    const g = baseline('yolov8'); let m = ''; try { patchNode(g, g.nodes[4].id, { from: [g.nodes[9].id] }); } catch (e) { m = e.message; } if (!/loop/.test(m)) throw new Error('a loop was accepted');
    const a = clone(g); a.nodes[14].from[1] = a.nodes[6].id; if (!/sizes differ/.test(evaluate(a).nodes[a.nodes[14].id].errors[0])) throw new Error('a size mismatch was missed');
    const b = clone(g); b.nodes[22].from.reverse(); if (!/fine to coarse/.test(evaluate(b).nodes[b.nodes[22].id].errors[0])) throw new Error('a wrong scale order was missed'); const x = clone(g); x.nodes[14].from[1] = INPUT; if (!/only block 0/.test(evaluate(x).nodes[x.nodes[14].id].errors[0])) throw new Error('a later link to the image was missed'); return '4 of 4 caught';
  });
  T('Safety', 'Project files survive saving and loading', () => { const g = baseline('yolo26', 's'); eq(JSON.stringify(loadProject(saveProject(g)).graph.nodes), JSON.stringify(g.nodes), 'blocks'); let m = 0; for (const b of ['{', '{}', JSON.stringify({ schema: SCHEMA, version: 1, graph: { nodes: [] } })]) try { loadProject(b); } catch { m++; } eq(m, 3, 'damaged files refused'); return 'same blocks, and 3 damaged files refused'; });
  return out;
}
return { MEASURED, defineMeasured, applyMeasure, usedMeasured, isHead, measureSig, BACKBONES, BACKBONE_KINDS, backboneKey, defineBackbone, backboneOf, backboneStrides, backbonePlan, backboneTail, customBackbones, usedBackbones, replaceBackbone, PATTERNS, PLACES, OUT_SIZES, RECEIVES, outPython, defineModule, ownModules, usesBench, formula, pyramid, applyDesign, designCost, ablationSet, repair, repairAll, align, weightsFrom, modelInfo, ACTIVATIONS, activationOf, slug, TARGET, INPUT, M, CATS, BASE, REF, clone, at, consumers, sectionName, scaleChannels, scaledRepeats, unscale, parseYAML, importYAML, exportYAML, canonical, fileName, saveProject, loadProject, verifyScript, evaluate, interior, defaultSpec, insertAfter, insertChain, insertStage, removeNodes, stageOf, moveNodes, swapModule, patchNode, patchModel, removeOutput, addOutput, finerHead, History, baseline, guessScale, rng, randomEdit, runTests };
})();
