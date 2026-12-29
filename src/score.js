/* Scoring a test set the way pycocotools does, and the statistics around it. No DOM. */
const Score = (() => {
const THR = Array.from({ length: 10 }, (_, i) => i === 9 ? .95 : .5 + i * ((.95 - .5) / 9)), REC = Array.from({ length: 101 }, (_, i) => i === 100 ? 1 : i * .01), EPS = 2.220446049250313e-16;
const iou = (a, b) => { const w = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), h = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0); if (w <= 0 || h <= 0) return 0; const i = w * h; return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i); };
const imgKey = s => { s = String(s); return /^\d+$/.test(s) ? String(+s) : s; };
const order = (a, b) => { const x = +a, y = +b; return Number.isFinite(x) && Number.isFinite(y) ? x - y : a < b ? -1 : a > b ? 1 : 0; };
const mean = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN, sd = a => { if (a.length < 2) return NaN; const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };
const quantile = (a, q) => { if (!a.length) return NaN; const s = Float64Array.from(a).sort(), p = (s.length - 1) * q, k = Math.floor(p); return s[k] + (s[Math.min(s.length - 1, k + 1)] - s[k]) * (p - k); }, median = a => quantile(a, .5);

/* AP and recall at IoU 0.50 to 0.95 for every class, with the matching rule and the 101-point curve of pycocotools.
   gt: {img, cls, x0, y0, x1, y1}; dt: the same with score. Each IoU threshold is matched on its own. */
function evaluate(gt, dt, { maxDet = 300, agnostic = false } = {}) {
  const cls = b => agnostic ? 0 : b.cls, G = new Map(), D = new Map(), put = (M, b) => { const k = b.img + '\u0000' + cls(b); (M.get(k) || M.set(k, []).get(k)).push(b); };
  gt.forEach(b => put(G, b)); dt.forEach(b => put(D, b)); for (const [k, d] of D) D.set(k, d.map((b, i) => [b, i]).sort((p, q) => q[0].score - p[0].score || p[1] - q[1]).slice(0, maxDet).map(p => p[0]));
  const imgs = [...new Set([...gt, ...dt].map(b => b.img))].sort(order), classes = [...new Set(gt.map(cls))].sort((a, b) => a - b);
  const out = { thr: THR, classes, n: {}, ap: {}, rec: {}, pr: {}, pairs: [], match: { 0: { dets: new Set(), gts: new Map() }, 5: { dets: new Set(), gts: new Map() } }, dets: 0 };
  for (const c of classes) {
    const sc = [], hit = THR.map(() => []); let npig = 0;
    for (const im of imgs) {
      const k = im + '\u0000' + c, g = G.get(k) || [], d = D.get(k) || []; npig += g.length; if (!d.length) continue; const m = d.map(a => g.map(b => iou(a, b)));
      THR.forEach((t, ti) => { const taken = new Uint8Array(g.length); d.forEach((a, di) => { let cur = Math.min(t, 1 - 1e-10), best = -1; for (let gi = 0; gi < g.length; gi++) { if (taken[gi] || m[di][gi] < cur) continue; cur = m[di][gi]; best = gi; } hit[ti].push(best >= 0 ? 1 : 0); if (best < 0) return; taken[best] = 1; if (ti === 0) out.pairs.push({ g: g[best], d: a, iou: m[di][best] }); const M = out.match[ti]; if (M) { M.dets.add(a); M.gts.set(g[best], a); } }); });
      d.forEach(a => sc.push(a.score));
    }
    const idx = sc.map((_, i) => i).sort((a, b) => sc[b] - sc[a] || a - b), nd = idx.length; out.n[c] = npig; out.ap[c] = []; out.rec[c] = []; out.pr[c] = {}; out.dets += nd;
    THR.forEach((t, ti) => {
      const rc = new Float64Array(nd), pr = new Float64Array(nd); let tp = 0, fp = 0; idx.forEach((j, i) => { hit[ti][j] ? tp++ : fp++; rc[i] = tp / npig; pr[i] = tp / (fp + tp + EPS); });
      for (let i = nd - 1; i > 0; i--) if (pr[i] > pr[i - 1]) pr[i - 1] = pr[i];
      const q = new Float64Array(101); let i = 0; REC.forEach((r, k) => { while (i < nd && rc[i] < r) i++; q[k] = i < nd ? pr[i] : 0; });
      out.ap[c][ti] = mean(Array.from(q)); out.rec[c][ti] = nd ? rc[nd - 1] : 0; if (ti === 0 || ti === 5 || ti === 8) out.pr[c][ti] = q;
    });
  }
  const over = f => THR.map((_, ti) => mean(classes.map(c => f(c)[ti])));
  out.mAP = over(c => out.ap[c]); out.mRec = over(c => out.rec[c]); out.map5095 = mean(out.mAP); out.found = out.mRec[0]; out.placement = out.mRec[0] ? out.mRec[5] / out.mRec[0] : NaN; out.ar = mean(out.mRec);
  out.tpShare = out.pairs.length ? out.pairs.filter(p => p.iou >= .75).length / out.pairs.length : NaN;
  return out;
}
/* What goes wrong at one IoU threshold, counted with the definitions of TIDE (Bolya et al. 2020) for boxes above a
   confidence. These are counts. They are not TIDE's AP gains. */
function errors(gt, dt, match, tf, conf = .25, tb = .1) {
  const by = new Map(); gt.forEach(g => (by.get(g.img) || by.set(g.img, []).get(g.img)).push(g)); const out = { tp: 0, cls: 0, loc: 0, both: 0, dupe: 0, bkg: 0, miss: 0 }, covered = new Set();
  for (const d of dt) {
    if (d.score < conf) continue; if (match.dets.has(d)) { out.tp++; continue; } let s = 0, o = 0, gs = null, go = null;
    for (const g of by.get(d.img) || []) { const v = iou(d, g); if (g.cls === d.cls) { if (v > s) { s = v; gs = g; } } else if (v > o) { o = v; go = g; } }
    if (s >= tf) out.dupe++; else if (o >= tf) { out.cls++; covered.add(go); } else if (s >= tb) { out.loc++; covered.add(gs); } else if (o >= tb) out.both++; else out.bkg++;
  }
  for (const g of gt) { const d = match.gts.get(g); if (!(d && d.score >= conf) && !covered.has(g)) out.miss++; }
  return out;
}
/* For every true box: the detected class of the best overlapping box above a confidence, or missed. */
function confusion(gt, dt, conf = .25, thr = .5) {
  const by = new Map(); dt.forEach(d => { if (d.score >= conf) (by.get(d.img) || by.set(d.img, []).get(d.img)).push(d); }); const m = new Map();
  for (const g of gt) { let best = null, bi = thr; for (const d of by.get(g.img) || []) { const v = iou(g, d); if (v >= bi) { bi = v; best = d; } } const k = g.cls + '>' + (best ? best.cls : 'miss'); m.set(k, (m.get(k) || 0) + 1); }
  return m;
}
/* Box error of the boxes found at IoU 0.5, in pixels of the model input. scale(img) turns image pixels into input pixels. */
function boxErrors(pairs, scale) {
  return pairs.map(({ g, d, iou }) => { const r = scale(g.img), gw = g.x1 - g.x0, gh = g.y1 - g.y0, dw = d.x1 - d.x0, dh = d.y1 - d.y0; return { iou, score: d.score, cls: g.cls, size: Math.sqrt(gw * gh) * r, off: Math.hypot((d.x0 + d.x1 - g.x0 - g.x1) / 2, (d.y0 + d.y1 - g.y0 - g.y1) / 2) * r, offNative: Math.hypot((d.x0 + d.x1 - g.x0 - g.x1) / 2, (d.y0 + d.y1 - g.y0 - g.y1) / 2), dw: (dw - gw) * r, dh: (dh - gh) * r }; });
}
const EDGES = [0, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 1e9];
function bySize(e, min = 20) {
  const out = []; for (let i = 0; i + 1 < EDGES.length; i++) { const b = e.filter(x => x.size >= EDGES[i] && x.size < EDGES[i + 1]); if (b.length < min) continue; out.push({ lo: EDGES[i], hi: EDGES[i + 1], n: b.length, size: median(b.map(x => x.size)), off: median(b.map(x => x.off)), off90: quantile(b.map(x => x.off), .9), dw: median(b.map(x => Math.abs(x.dw))), dh: median(b.map(x => Math.abs(x.dh))) }); }
  return out;
}
/* Class numbers in a predictions file can start at 1 (Ultralytics does this for your own datasets). Returns the shift that fits the labels. */
function classShift(gt, dt) {
  const by = new Map(); gt.forEach(g => (by.get(g.img) || by.set(g.img, []).get(g.img)).push(g)); const top = dt.filter(d => d.score >= .25), count = s => top.reduce((n, d) => n + ((by.get(d.img) || []).some(g => g.cls === d.cls + s && iou(g, d) >= .5) ? 1 : 0), 0);
  const a = count(0), b = count(-1); return b > a ? -1 : 0;
}
/* --- statistics --- */
function lgamma(x) { const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, .001208650973866179, -.000005395239384953]; let y = x, t = x + 5.5, s = 1.000000000190015; t -= (x + .5) * Math.log(t); for (const v of c) s += v / ++y; return -t + Math.log(2.5066282746310005 * s / x); }
function betainc(a, b, x) {
  if (x <= 0) return 0; if (x >= 1) return 1; const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  const cf = (a, b, x) => { let c = 1, d = 1 - (a + b) * x / (a + 1); d = 1 / (Math.abs(d) < 1e-30 ? 1e-30 : d); let h = d; for (let m = 1; m <= 300; m++) { const m2 = 2 * m; let aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2)); d = 1 + aa * d; d = 1 / (Math.abs(d) < 1e-30 ? 1e-30 : d); c = 1 + aa / c; if (Math.abs(c) < 1e-30) c = 1e-30; h *= d * c; aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1)); d = 1 + aa * d; d = 1 / (Math.abs(d) < 1e-30 ? 1e-30 : d); c = 1 + aa / c; if (Math.abs(c) < 1e-30) c = 1e-30; const del = d * c; h *= del; if (Math.abs(del - 1) < 3e-14) break; } return h; };
  return x < (a + 1) / (a + b + 2) ? bt * cf(a, b, x) / a : 1 - bt * cf(b, a, 1 - x) / b;
}
/* Welch's t-test, two-sided. Each group needs at least two runs. */
function welch(a, b) {
  if (a.length < 2 || b.length < 2) return null; const va = sd(a) ** 2 / a.length, vb = sd(b) ** 2 / b.length, diff = mean(a) - mean(b); if (va + vb === 0) return { diff, t: diff ? Infinity : 0, df: a.length + b.length - 2, p: diff ? 0 : 1 };
  const t = diff / Math.sqrt(va + vb), df = (va + vb) ** 2 / (va ** 2 / (a.length - 1) + vb ** 2 / (b.length - 1)); return { diff, t, df, p: betainc(df / 2, .5, df / (df + t * t)) };
}
/* --- files --- */
function predictions(j) {
  if (typeof j === 'string') try { j = JSON.parse(j); } catch { throw new Error('This is not a JSON file.'); } if (!Array.isArray(j) || (j.length && !(j[0].bbox && 'score' in j[0] && 'image_id' in j[0]))) throw new Error('This is not a predictions file. It should be a list with image_id, category_id, bbox and score, as "yolo val save_json=True" writes.');
  return j.map(p => ({ img: imgKey(p.image_id), cls: +p.category_id, score: +p.score, x0: p.bbox[0], y0: p.bbox[1], x1: p.bbox[0] + p.bbox[2], y1: p.bbox[1] + p.bbox[3] }));
}
const stemOf = n => String(n).split(/[\\/]/).pop().replace(/\.[^.]*$/, '');
function cocoTruth(j) {
  if (!j || !Array.isArray(j.images) || !Array.isArray(j.annotations)) throw new Error('This is not a COCO annotation file: it has no "images" and "annotations" lists.');
  const id = new Map(), images = new Map(); j.images.forEach(im => { const k = imgKey(im.file_name ? stemOf(im.file_name) : im.id); id.set(String(im.id), k); images.set(k, { W: im.width, H: im.height, name: im.file_name || String(im.id), id: imgKey(im.id) }); });
  const cats = (j.categories || []).map(c => c.id).sort((a, b) => a - b), names = []; (j.categories || []).forEach(c => { names[cats.indexOf(c.id)] = c.name ?? String(c.id); });
  const gt = j.annotations.filter(a => !a.iscrowd).map(a => ({ img: id.get(String(a.image_id)) ?? imgKey(a.image_id), cls: cats.length ? cats.indexOf(a.category_id) : +a.category_id, x0: a.bbox[0], y0: a.bbox[1], x1: a.bbox[0] + a.bbox[2], y1: a.bbox[1] + a.bbox[3] }));
  return { gt, images, names, ids: new Map([...images].map(([k, v]) => [v.id, k])) };
}
/* results.csv of an Ultralytics training run. */
function trainingLog(text) {
  const rows = String(text).trim().split(/\r?\n/).map(l => l.split(',').map(s => s.trim())), head = rows.shift(); if (!head || !head.includes('epoch')) throw new Error('This is not a results.csv of Ultralytics: it has no "epoch" column.');
  const col = n => { const k = head.indexOf(n); return k < 0 ? null : rows.map(r => +r[k]); }, pick = (...n) => n.map(col).find(Boolean) || null;
  const log = { epoch: col('epoch'), trainBox: col('train/box_loss'), trainCls: col('train/cls_loss'), trainDfl: col('train/dfl_loss'), valBox: col('val/box_loss'), valCls: col('val/cls_loss'), valDfl: col('val/dfl_loss'), p: pick('metrics/precision(B)'), r: pick('metrics/recall(B)'), map50: pick('metrics/mAP50(B)'), map: pick('metrics/mAP50-95(B)') };
  if (!log.map) throw new Error('This results.csv has no "metrics/mAP50-95(B)" column, so it is not from a detection run.');
  const fit = log.map.map((v, i) => .9 * v + .1 * log.map50[i]); let best = 0; fit.forEach((v, i) => { if (v > fit[best]) best = i; }); log.best = best; log.last = log.epoch.length - 1; return log;
}
/* "hripcb_v8n_s1" is seed 1 of the group "hripcb_v8n". */
function runName(name) { const m = String(name).match(/^(.*?)[_\-. ]*(?:seed|s)[_\-]?(\d+)$/i); return m && m[1] ? { group: m[1], seed: +m[2] } : { group: String(name), seed: null }; }
return { THR, iou, imgKey, stemOf, mean, sd, median, quantile, evaluate, errors, confusion, boxErrors, bySize, classShift, welch, betainc, predictions, cocoTruth, trainingLog, runName };
})();
if (typeof module !== 'undefined') module.exports = Score;
