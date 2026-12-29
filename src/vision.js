/* Image side of YOLOscope: labels, defect size per stage, detections and verdicts. No DOM. */
const Vision = (() => {
const LEVELS = [4, 8, 16, 32];
/* YOLO label text: "class x y w h", all but the class between 0 and 1. Polygons are turned into their box. */
function parseLabels(text) {
  const out = [];
  String(text).replace(/^\uFEFF/, '').split(/\r?\n/).forEach((l, i) => {
    const t = l.trim(); if (!t) return; const v = t.split(/[\s,]+/).map(Number), bad = m => { throw new Error(`Label line ${i + 1}: ${m}`); };
    if (v.some(Number.isNaN)) bad(`"${t.slice(0, 30)}" is not a list of numbers`);
    if (v.length < 5) bad('needs a class and four numbers: x y w h');
    if (!Number.isInteger(v[0]) || v[0] < 0) bad('the class must be a whole number from 0');
    let [cls, x, y, w, h] = v;
    if (v.length > 6) { if (v.length % 2 === 0) bad('a polygon needs pairs of x and y'); const X = v.slice(1).filter((_, k) => k % 2 === 0), Y = v.slice(1).filter((_, k) => k % 2), x0 = Math.min(...X), x1 = Math.max(...X), y0 = Math.min(...Y), y1 = Math.max(...Y); [x, y, w, h] = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]; }
    if ([x, y, w, h].some(n => n < 0 || n > 1.001)) bad('positions must be between 0 and 1. These look like pixels');
    if (!(w > 0 && h > 0)) bad('the box has no size');
    out.push({ cls, x, y, w, h });
  });
  return out;
}
/* Pascal VOC .xml labels, as HRIPCB is released: boxes in pixels with the image size. A class is found by its name;
   a name that is not in the list yet is added at the end. */
const nameIndex = (names, name) => { const n = s => String(s).toLowerCase().replace(/[\s_-]+/g, ''); return Array.from(names).findIndex(x => x != null && n(x) === n(name)); };
function parseVOC(text, names) {
  const pick = (s, tag) => { const m = s.match(new RegExp(`<${tag}>\\s*([^<]*?)\\s*</${tag}>`)); return m ? m[1] : null; }, W = +pick(text, 'width'), H = +pick(text, 'height'), out = [];
  if (!(W > 0 && H > 0)) throw new Error('this XML file has no image size, so it is not a Pascal VOC label file');
  for (const o of text.match(/<object>[\s\S]*?<\/object>/g) || []) { const name = pick(o, 'name'), v = ['xmin', 'ymin', 'xmax', 'ymax'].map(t => +pick(o, t)); if (!name || v.some(x => !Number.isFinite(x)) || v[2] <= v[0] || v[3] <= v[1]) throw new Error(`the box of "${name}" is not complete`); let cls = nameIndex(names, name); if (cls < 0) { cls = names.length; names.push(name); } out.push({ cls, name, x: (v[0] + v[2]) / 2 / W, y: (v[1] + v[3]) / 2 / H, w: (v[2] - v[0]) / W, h: (v[3] - v[1]) / H }); }
  return { W, H, labels: out };
}
const toPixels = (l, W, H) => ({ ...(l.name ? { name: l.name } : {}), cls: l.cls, x0: Math.max(0, (l.x - l.w / 2) * W), y0: Math.max(0, (l.y - l.h / 2) * H), x1: Math.min(W, (l.x + l.w / 2) * W), y1: Math.min(H, (l.y + l.h / 2) * H) });

/* Same letterbox arithmetic as Ultralytics. */
function fit(W, H, iw, ih = iw) {
  const r = Math.min(ih / H, iw / W), nw = Math.round(W * r), nh = Math.round(H * r);
  return { r, nw, nh, left: Math.round((iw - nw) / 2 - .1), top: Math.round((ih - nh) / 2 - .1), iw, ih };
}
/* Bilinear resize in OpenCV's own integer arithmetic (11-bit weights), so a model sees the same pixels here as in
   Ultralytics. Grey padding 114. rgba in, planar RGB 0-1 out. */
function axis(n, scale, len) {
  const at = new Int32Array(n), a = new Int32Array(n), b = new Int32Array(n), even = v => { const f = Math.floor(v), d = v - f; return d < .5 ? f : d > .5 ? f + 1 : f + (f & 1); };
  for (let i = 0; i < n; i++) { let p = Math.fround((i + .5) * scale - .5), k = Math.floor(p); p = Math.fround(p - k); if (k < 0) { k = 0; p = 0; } if (k >= len - 1) { k = len - 1; p = 0; } at[i] = k; a[i] = even(Math.fround(Math.fround(1 - p) * 2048)); b[i] = even(Math.fround(p * 2048)); }
  return { at, a, b };
}
function letterbox(rgba, W, H, iw, ih = iw) {
  const f = fit(W, H, iw, ih), n = iw * ih, out = new Float32Array(3 * n).fill(114 / 255), X = axis(f.nw, W / f.nw, W), Y = axis(f.nh, H / f.nh, H), rows = new Map();
  const row = y => { let r = rows.get(y); if (r) return r; r = new Int32Array(f.nw * 3); for (let x = 0; x < f.nw; x++) { const p = (y * W + X.at[x]) * 4, q = X.at[x] + 1 < W ? p + 4 : p; for (let c = 0; c < 3; c++) r[3 * x + c] = rgba[p + c] * X.a[x] + rgba[q + c] * X.b[x]; } if (rows.size > 3) rows.delete(rows.keys().next().value); rows.set(y, r); return r; };
  for (let y = 0; y < f.nh; y++) {
    const r0 = row(Y.at[y]), r1 = row(Math.min(H - 1, Y.at[y] + 1)), a = Y.a[y], b = Y.b[y], o = (y + f.top) * iw + f.left;
    for (let x = 0; x < f.nw; x++) for (let c = 0; c < 3; c++) { const k = 3 * x + c; out[c * n + o + x] = Math.min(255, Math.max(0, (((a * (r0[k] >> 4)) >> 16) + ((b * (r1[k] >> 4)) >> 16) + 2) >> 2)) / 255; }
  }
  return { data: out, fit: f };
}
/* The input averaged over each cell of a stride: the most plain-pixel detail that a map of that size can hold. */
function averaged(lb, s) {
  const { iw, ih } = lb.fit, w = Math.ceil(iw / s), h = Math.ceil(ih / s), n = iw * ih, out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const x1 = Math.min(iw, (x + 1) * s), y1 = Math.min(ih, (y + 1) * s), k = (y * w + x) * 4; let a = 0, b = 0, c = 0, m = 0; for (let j = y * s; j < y1; j++) for (let i = x * s; i < x1; i++) { const p = j * iw + i; a += lb.data[p]; b += lb.data[n + p]; c += lb.data[2 * n + p]; m++; } out[k] = a / m * 255; out[k + 1] = b / m * 255; out[k + 2] = c / m * 255; out[k + 3] = 255; }
  return { data: out, w, h };
}
/* Rule of thumb from the spec: how many cells the shorter side of a defect covers. */
const cells = (box, scale, stride) => Math.min(box.x1 - box.x0, box.y1 - box.y0) * scale / stride;
const status = (c, clear = 2, lost = 1) => c >= clear ? 'clear' : c >= lost ? 'risk' : 'lost';
function tiles(W, H, t, overlap = .2) { const n = L => L <= t ? 1 : Math.ceil((L - overlap * t) / ((1 - overlap) * t)); return n(W) * n(H); }

function iou(a, b) { const w = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), h = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0); if (w <= 0 || h <= 0) return 0; const i = w * h; return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i); }
/* Raw model output to candidate boxes in image pixels, before any filter. */
function decode(data, dims, f, W, H, e2e, extra = 0) {
  const out = { n: 0, nc: 0, e2e, box: null, score: null, top: null, cls: null, data, dims, extra, f };
  const put = (k, x0, y0, x1, y1) => { out.box[4 * k] = Math.min(W, Math.max(0, (x0 - f.left) / f.r)); out.box[4 * k + 1] = Math.min(H, Math.max(0, (y0 - f.top) / f.r)); out.box[4 * k + 2] = Math.min(W, Math.max(0, (x1 - f.left) / f.r)); out.box[4 * k + 3] = Math.min(H, Math.max(0, (y1 - f.top) / f.r)); };
  if (e2e) { const n = out.n = dims[1]; out.box = new Float32Array(4 * n); out.top = new Float32Array(n); out.cls = new Int32Array(n); for (let i = 0; i < n; i++) { const k = i * dims[2]; put(i, data[k], data[k + 1], data[k + 2], data[k + 3]); out.top[i] = data[k + 4]; out.cls[i] = data[k + 5]; } return out; }
  const nc = out.nc = dims[1] - 4 - extra, n = out.n = dims[2]; out.box = new Float32Array(4 * n); out.top = new Float32Array(n); out.cls = new Int32Array(n); out.score = data.subarray(4 * n, (4 + nc) * n);
  for (let i = 0; i < n; i++) { const x = data[i], y = data[n + i], w = data[2 * n + i] / 2, h = data[3 * n + i] / 2; put(i, x - w, y - h, x + w, y + h); let b = 0, bc = 0; for (let c = 0; c < nc; c++) { const v = out.score[c * n + i]; if (v > b) { b = v; bc = c; } } out.top[i] = b; out.cls[i] = bc; }
  return out;
}
/* the numbers after the classes of one candidate: keypoints (x, y, visibility) or mask coefficients */
function extraOf(r, i) {
  const o = new Float32Array(r.extra); if (r.e2e) { const k = i * r.dims[2] + 6; for (let j = 0; j < r.extra; j++) o[j] = r.data[k + j]; }
  else { const n = r.n; for (let j = 0; j < r.extra; j++) o[j] = r.data[(4 + r.nc + j) * n + i]; } return o;
}
/* keypoints of one candidate in photo pixels */
function keypoints(r, i, K, dim) { const e = extraOf(r, i), f = r.f, out = []; for (let k = 0; k < K; k++) out.push({ x: (e[k * dim] - f.left) / f.r, y: (e[k * dim + 1] - f.top) / f.r, v: dim > 2 ? e[k * dim + 2] : 1 }); return out; }
/* the mask of one candidate at the size of the prototype maps, cut to its box (as Ultralytics' process_mask) */
function maskOf(r, i, protos, pd) {
  const e = extraOf(r, i), [M, mh, mw] = pd, f = r.f, sx = mw / f.iw, sy = mh / f.ih, m = new Uint8Array(mh * mw), b = boxAt(r, i);
  const X0 = (b.x0 * f.r + f.left) * sx, Y0 = (b.y0 * f.r + f.top) * sy, X1 = (b.x1 * f.r + f.left) * sx, Y1 = (b.y1 * f.r + f.top) * sy;
  for (let y = Math.max(0, Math.floor(Y0)); y < Math.min(mh, Math.ceil(Y1)); y++) for (let x = Math.max(0, Math.floor(X0)); x < Math.min(mw, Math.ceil(X1)); x++) { if (x + .5 < X0 || x + .5 > X1 || y + .5 < Y0 || y + .5 > Y1) continue; let t = 0; for (let j = 0; j < M; j++) t += e[j] * protos[j * mh * mw + y * mw + x]; if (t > 0) m[y * mw + x] = 1; }
  return { m, w: mw, h: mh };
}
const boxAt = (r, i) => ({ x0: r.box[4 * i], y0: r.box[4 * i + 1], x1: r.box[4 * i + 2], y1: r.box[4 * i + 3] });
/* Confidence filter, then per-class non-maximum suppression (0.7, at most 300), as in Ultralytics predict. */
function detections(r, conf, nms = .7) {
  const idx = []; for (let i = 0; i < r.n; i++) if (r.top[i] > conf) idx.push(i); idx.sort((a, b) => r.top[b] - r.top[a]);
  const keep = []; for (const i of idx) { const b = { ...boxAt(r, i), cls: r.cls[i], conf: r.top[i], i }; if (r.e2e || !keep.some(k => k.cls === b.cls && iou(k, b) > nms)) keep.push(b); if (keep.length >= 300) break; } return keep;
}
/* As an Ultralytics test does it: every class of a candidate above the confidence counts (multi-label), then
   per-class non-maximum suppression, then at most 300 boxes per image. */
function detectionsVal(r, conf = .001, nms = .7, max = 300) {
  const c = []; if (r.e2e || !r.score) { for (let i = 0; i < r.n; i++) if (r.top[i] > conf) c.push([i, r.cls[i], r.top[i]]); } else for (let k = 0; k < r.nc; k++) for (let i = 0, o = k * r.n; i < r.n; i++) if (r.score[o + i] > conf) c.push([i, k, r.score[o + i]]);
  c.sort((a, b) => b[2] - a[2]); if (c.length > 30000) c.length = 30000; const keep = [], per = new Map();
  for (const [i, cls, s] of c) { const b = { ...boxAt(r, i), cls, conf: s, i }, same = per.get(cls) || per.set(cls, []).get(cls); if (!r.e2e && same.some(k => iou(k, b) > nms)) continue; same.push(b); keep.push(b); if (keep.length >= max) break; }
  return keep;
}
/* Compares detections with labels. Each detection can explain at most one label. */
function judge(labels, dets, thr, raw) {
  const g = labels.map(l => ({ ...l, state: 'missed', iou: 0, det: null })), used = new Set();
  dets.forEach((d, k) => { let best = -1, bi = thr; g.forEach((l, i) => { if (l.state === 'found' || l.cls !== d.cls) return; const v = iou(l, d); if (v >= bi) { bi = v; best = i; } }); if (best >= 0) { Object.assign(g[best], { state: 'found', iou: bi, det: k }); used.add(k); } });
  const tp = used.size, pass = (state, ok) => g.forEach(l => { if (l.state !== 'missed') return; let bi = 0, b = -1; dets.forEach((d, k) => { if (used.has(k)) return; const v = iou(l, d); if (v > bi && ok(l, d, v)) { bi = v; b = k; } }); if (b >= 0) { Object.assign(l, { state, iou: bi, det: b }); used.add(b); } });
  pass('class', (l, d, v) => d.cls !== l.cls && v >= thr); pass('loose', (l, d, v) => d.cls === l.cls && v >= .1);
  if (raw) g.forEach(l => { if (l.state === 'found') return; let s = 0, near = 0; for (let i = 0; i < raw.n; i++) { const c = raw.score ? (l.cls < raw.nc ? raw.score[l.cls * raw.n + i] : 0) : raw.cls[i] === l.cls ? raw.top[i] : 0; if (c <= s) continue; if (iou(l, boxAt(raw, i)) >= thr) s = c; } l.hint = s; });
  const extra = dets.map((d, k) => ({ ...d, k })).filter(d => !used.has(d.k)).map(d => ({ ...d, twice: g.some(l => l.cls === d.cls && iou(l, d) >= thr) }));
  return { labels: g, extra, tp, precision: dets.length ? tp / dets.length : null, recall: g.length ? tp / g.length : null };
}
return { LEVELS, parseLabels, parseVOC, nameIndex, toPixels, fit, letterbox, averaged, cells, status, tiles, iou, decode, detections, detectionsVal, judge, extraOf, keypoints, maskOf };
})();
