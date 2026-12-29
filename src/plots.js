/* Figures for a paper, as SVG in points: one column is 252 pt (89 mm), a page width 518 pt (183 mm).
   Three text sizes (9, 8, 7 pt), open frame, and no group is told apart by colour alone. No DOM. */
const Plot = (() => {
const FONT = 'Arial, Helvetica, sans-serif', INK = '#000000', GREY = '#6B6B6B', GRID = '#E6E6E6', W1 = 252, W2 = 518;
const HUE = ['#0072B2', '#D55E00', '#009E73', '#B5548C', '#000000', '#8C6D00', '#3B7FB5', '#7A3E9D'], DASH = ['', '5 2', '1.5 2', '6 2 1.5 2', '3 1.2', '8 2'], SHAPE = ['circle', 'square', 'tri', 'diamond', 'down', 'circle'];
const { THR, mean, sd, median, quantile } = Score;
const x = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'), f = v => +(+v).toFixed(2), wide = (s, size = 8) => String(s).length * size * .52;
const txt = (X, Y, s, o = {}) => `<text x="${f(X)}" y="${f(Y)}" font-size="${o.size || 8}" fill="${o.fill || INK}"${o.anchor ? ` text-anchor="${o.anchor}"` : ''}${o.bold ? ' font-weight="700"' : ''}${o.rot ? ` transform="rotate(${o.rot} ${f(X)} ${f(Y)})"` : ''}>${x(s)}</text>`;
const line = (x1, y1, x2, y2, c = INK, w = .8, dash = '') => `<line x1="${f(x1)}" y1="${f(y1)}" x2="${f(x2)}" y2="${f(y2)}" stroke="${c}" stroke-width="${w}"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`;
const path = (pts, c, k = 0, w = 1.3, op = 1) => pts.length < 2 ? '' : `<path d="M${pts.map(p => `${f(p[0])} ${f(p[1])}`).join('L')}" fill="none" stroke="${c}" stroke-width="${w}"${DASH[k] ? ` stroke-dasharray="${DASH[k]}"` : ''}${op < 1 ? ` stroke-opacity="${op}"` : ''} stroke-linejoin="round"/>`;
function mark(k, X, Y, c, s = 2.5, open = false) {
  const a = `fill="${open ? '#fff' : c}" stroke="${c}" stroke-width="0.9"`, p = q => `<path d="${q}" ${a}/>`; X = f(X); Y = f(Y);
  return { circle: `<circle cx="${X}" cy="${Y}" r="${s}" ${a}/>`, square: `<rect x="${f(X - s * .9)}" y="${f(Y - s * .9)}" width="${f(s * 1.8)}" height="${f(s * 1.8)}" ${a}/>`, tri: p(`M${X} ${f(Y - s * 1.2)}L${f(X + s * 1.1)} ${f(Y + s * .9)}L${f(X - s * 1.1)} ${f(Y + s * .9)}Z`), down: p(`M${X} ${f(Y + s * 1.2)}L${f(X + s * 1.1)} ${f(Y - s * .9)}L${f(X - s * 1.1)} ${f(Y - s * .9)}Z`), diamond: p(`M${X} ${f(Y - s * 1.3)}L${f(X + s * 1.3)} ${Y}L${X} ${f(Y + s * 1.3)}L${f(X - s * 1.3)} ${Y}Z`) }[SHAPE[k % SHAPE.length]];
}
function ticks(lo, hi, n = 5) { const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].map(m => m * p).find(v => v >= raw - 1e-12), out = []; for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9; v += s) out.push(+v.toPrecision(12)); return out; }
const DEFS = '<defs><pattern id="hatch" width="3.2" height="3.2" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="3.2" height="3.2" fill="#fff"/><line x1="0" y1="0" x2="0" y2="3.2" stroke="#0072B2" stroke-width="1.5"/></pattern></defs>';
const svg = (w, h, body) => `<svg xmlns="http://www.w3.org/2000/svg" width="${w}pt" height="${f(h)}pt" viewBox="0 0 ${w} ${f(h)}" font-family="${FONT}"><rect width="${w}" height="${f(h)}" fill="#fff"/>${DEFS}${body}</svg>`;
/* Open frame: left and bottom spine, ticks outward. x.cats gives names at 0, 1, 2 and so on. */
function axes(o) {
  const sc = a => a.log ? Math.log : v => v, at = (a, len) => { const s = sc(a), lo = s(a.lo), hi = s(a.hi); return v => (s(v) - lo) / (hi - lo) * len; }, ax = at(o.x, o.w), ay = at(o.y, o.h), X = v => o.x0 + ax(v), Y = v => o.y0 + o.h - ay(v), fmt = a => a.fmt || (v => String(+(+v).toPrecision(3)));
  let s = ''; if (o.y.grid) o.y.ticks.forEach(t => { s += line(o.x0, Y(t), o.x0 + o.w, Y(t), GRID, .5); }); if (o.x.grid) o.x.ticks.forEach(t => { s += line(X(t), o.y0, X(t), o.y0 + o.h, GRID, .5); });
  s += `<path d="M${f(o.x0)} ${f(o.y0)}V${f(o.y0 + o.h)}H${f(o.x0 + o.w)}" fill="none" stroke="${INK}" stroke-width="0.8"/>`;
  const names = o.x.cats, slot = names ? o.w / names.length : 0, turn = names && names.some(n => wide(n, 7) > slot - 3);
  (names ? names.map((_, i) => i) : o.x.ticks).forEach(t => { s += line(X(t), o.y0 + o.h, X(t), o.y0 + o.h + 3); if (!o.x.hide) s += names ? (turn ? txt(X(t) + 2, o.y0 + o.h + 10, names[t], { size: 7, anchor: 'end', rot: -35 }) : txt(X(t), o.y0 + o.h + 11, names[t], { size: 7, anchor: 'middle' })) : txt(X(t), o.y0 + o.h + 11, fmt(o.x)(t), { size: 7, anchor: 'middle' }); });
  o.y.ticks.forEach(t => { s += line(o.x0 - 3, Y(t), o.x0, Y(t)); if (!o.y.hide) s += o.y.cats ? txt(o.x0 - 5, Y(t) + 2.6, o.y.cats[t], { size: 8, anchor: 'end' }) : txt(o.x0 - 5, Y(t) + 2.5, fmt(o.y)(t), { size: 7, anchor: 'end' }); });
  const drop = names && turn ? 12 + Math.max(...names.map(n => wide(n, 7))) * .58 : 23;
  if (o.x.label) s += txt(o.x0 + o.w / 2, o.y0 + o.h + drop, o.x.label, { size: 9, anchor: 'middle' }); if (o.y.label) s += txt(o.x0 - (o.y.pad || 27), o.y0 + o.h / 2, o.y.label, { size: 9, anchor: 'middle', rot: -90 });
  return { X, Y, s, bottom: o.y0 + o.h + drop + (o.x.label ? 4 : -8) };
}
/* A frameless key under the axes. Each entry repeats the dash and the marker of its series. */
function key(items, x0, y, width) {
  let s = '', X = x0, Y = y; items.forEach(it => { const w = 22 + wide(it.label) + 10; if (X + w > x0 + width + 1 && X > x0) { X = x0; Y += 11; } if (it.box) s += `<rect x="${f(X)}" y="${f(Y - 6.5)}" width="12" height="7" fill="${it.box}" stroke="${it.color || INK}" stroke-width="0.7"/>`; else { if (it.dash !== undefined) s += path([[X, Y - 3], [X + 16, Y - 3]], it.color, it.dash, it.w || 1.3); if (it.shape !== undefined) s += mark(it.shape, X + 8, Y - 3, it.color, 2.3, it.open); } s += txt(X + (it.box ? 16 : 20), Y, it.label); X += w + (it.box ? -4 : 0); });
  return { s, bottom: Y + 4 };
}
const letter = (X, Y, l) => txt(X, Y, l, { size: 10, bold: true });
const clean = s => String(s).replace(/_/g, ' '), cname = (names, c) => clean(names[c] ?? `class ${c}`);
const runsWith = g => g.runs.filter(r => r.res), nruns = g => { const n = runsWith(g).length; return n === 1 ? 'one run' : `${n} runs`; };
const avg = (g, fn) => { const a = runsWith(g).map(fn); return a[0].map((_, i) => mean(a.map(v => v[i]))); }, spread = (g, fn) => { const a = runsWith(g).map(fn); return a[0].map((_, i) => a.length > 1 ? sd(a.map(v => v[i])) : 0); };

/* 1. AP against the IoU threshold. */
function apCurve(groups) {
  groups = groups.filter(g => runsWith(g).length); const a = axes({ x0: 40, y0: 8, w: W1 - 50, h: 138, x: { lo: .475, hi: .975, ticks: [.5, .6, .7, .8, .9], label: 'IoU threshold', fmt: v => v.toFixed(2) }, y: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'AP, mean over classes', grid: true, fmt: v => v.toFixed(2), pad: 30 } });
  let s = a.s + line(a.X(.75), 8, a.X(.75), 146, GREY, .7);
  groups.forEach((g, k) => { const m = avg(g, r => r.res.mAP), d = spread(g, r => r.res.mAP), c = HUE[k % HUE.length]; s += path(THR.map((t, i) => [a.X(t), a.Y(m[i])]), c, k % DASH.length); THR.forEach((t, i) => { if (d[i]) s += line(a.X(t), a.Y(Math.min(1, m[i] + d[i])), a.X(t), a.Y(Math.max(0, m[i] - d[i])), c, .8); s += mark(k, a.X(t), a.Y(m[i]), c, 2.2); }); });
  const k = groups.length > 1 ? key(groups.map((g, i) => ({ label: g.name, color: HUE[i % HUE.length], dash: i % DASH.length, shape: i })), 40, a.bottom + 12, W1 - 50) : { s: '', bottom: a.bottom };
  const many = groups.some(g => runsWith(g).length > 1);
  return { id: 'ap-over-iou', title: 'AP against the IoU threshold', svg: svg(W1, k.bottom + 2, s + k.s), caption: `AP, mean over classes, at IoU thresholds from 0.50 to 0.95 (${groups.map(g => `${g.name}: ${nruns(g)}`).join('; ')}). ${many ? 'Points are means over the runs and bars are one standard deviation. ' : ''}The grey line marks IoU 0.75.` };
}
/* 2. The same predictions scored with mAP50 and with mAP50-95. */
function scorePair(groups) {
  groups = groups.filter(g => runsWith(g).length); const n = groups.length, W = n > 3 ? W2 : W1, a = axes({ x0: 40, y0: 12, w: W - 50, h: 130, x: { lo: -.5, hi: n - .5, cats: groups.map(g => g.name), ticks: [] }, y: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'Score', grid: true, fmt: v => v.toFixed(2), pad: 30 } });
  let s = a.s; const bw = Math.min(26, (W - 50) / n * .3);
  groups.forEach((g, k) => [[r => r.res.mAP[0], -.55, '#0072B2'], [r => r.res.map5095, .55, 'url(#hatch)']].forEach(([fn, dx, fill]) => { const v = runsWith(g).map(fn), m = mean(v), d = v.length > 1 ? sd(v) : 0, X = a.X(k) + dx * bw; s += `<rect x="${f(X - bw / 2)}" y="${f(a.Y(m))}" width="${f(bw)}" height="${f(a.Y(0) - a.Y(m))}" fill="${fill}" stroke="#0072B2" stroke-width="0.8"/>`; if (d) s += line(X, a.Y(Math.min(1, m + d)), X, a.Y(Math.max(0, m - d)), INK, .9); s += txt(X, a.Y(Math.min(1, m + d)) - 3, m.toFixed(2), { size: 7, anchor: 'middle' }); }));
  const k = key([{ label: 'mAP50', box: '#0072B2', color: '#0072B2' }, { label: 'mAP50-95', box: 'url(#hatch)', color: '#0072B2' }], 40, a.bottom + 10, W - 50);
  return { id: 'map50-and-map50-95', title: 'mAP50 and mAP50-95', svg: svg(W, k.bottom + 2, s + k.s), caption: `The same predictions scored with mAP50 and with mAP50-95 (${groups.map(g => `${g.name}: ${nruns(g)}`).join('; ')}). ${groups.some(g => runsWith(g).length > 1) ? 'Bars are means and whiskers are one standard deviation over the runs.' : ''}` };
}
/* 3. Found and placed, by class. */
function foundPlaced(g, names) {
  const R = runsWith(g), cl = R[0].res.classes, rows = [...cl.map(c => [cname(names, c), mean(R.map(r => r.res.rec[c][0])), mean(R.map(r => r.res.rec[c][5]))]), ['All classes', mean(R.map(r => r.res.mRec[0])), mean(R.map(r => r.res.mRec[5]))]];
  const left = Math.min(110, 8 + Math.max(...rows.map(r => wide(r[0])))), h = rows.length * 15, a = axes({ x0: left, y0: 8, w: W1 - left - 14, h, x: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'Share of true defects', grid: true, fmt: v => v.toFixed(2) }, y: { lo: rows.length - .5, hi: -.5, ticks: rows.map((_, i) => i), cats: rows.map(r => r[0]) } });
  let s = a.s; rows.forEach((r, i) => { s += line(a.X(r[2]), a.Y(i), a.X(r[1]), a.Y(i), GREY, 1) + mark(1, a.X(r[2]), a.Y(i), '#D55E00', 2.4, true) + mark(0, a.X(r[1]), a.Y(i), '#0072B2', 2.6); });
  const k = key([{ label: 'found, IoU ≥ 0.50', color: '#0072B2', shape: 0 }, { label: 'found and placed, IoU ≥ 0.75', color: '#D55E00', shape: 1, open: true }], Math.min(left, 30), a.bottom + 12, W1 - 34);
  return { id: 'found-and-placed', title: 'Found and placed, by class', svg: svg(W1, k.bottom + 2, s + k.s), caption: `Recall at IoU 0.50 (found) and at IoU 0.75 (found and placed) for each class, ${g.name}, ${nruns(g)}, ${R[0].truth} true defects in ${R[0].images} images. Found rate ${mean(R.map(r => r.res.found)).toFixed(3)}, placement rate ${mean(R.map(r => r.res.placement)).toFixed(3)}.` };
}
/* 4. Share of the found boxes that reach each IoU. */
function iouShare(g) {
  const R = runsWith(g), T = Array.from({ length: 46 }, (_, i) => .5 + i * .01), curve = r => T.map(t => r.res.pairs.length ? r.res.pairs.filter(p => p.iou >= t - 1e-12).length / r.res.pairs.length : 0), C = R.map(curve), m = T.map((_, i) => mean(C.map(c => c[i])));
  const a = axes({ x0: 40, y0: 8, w: W1 - 50, h: 138, x: { lo: .5, hi: .95, ticks: [.5, .6, .7, .8, .9], label: 'IoU threshold', fmt: v => v.toFixed(2) }, y: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'Share of found boxes', grid: true, fmt: v => v.toFixed(2), pad: 30 } });
  let s = a.s + line(a.X(.75), 8, a.X(.75), 146, GREY, .7); if (R.length > 1) s += `<path d="M${T.map((t, i) => `${f(a.X(t))} ${f(a.Y(Math.max(...C.map(c => c[i]))))}`).join('L')}L${T.map((t, i) => `${f(a.X(t))} ${f(a.Y(Math.min(...C.map(c => c[i]))))}`).reverse().join('L')}Z" fill="#0072B2" fill-opacity="0.18"/>`;
  s += path(T.map((t, i) => [a.X(t), a.Y(m[i])]), '#0072B2', 0, 1.5) + mark(0, a.X(.75), a.Y(m[25]), '#0072B2', 2.6) + txt(a.X(.75) + 6, a.Y(m[25]) - 5, m[25].toFixed(2), { size: 8 });
  return { id: 'share-reaching-iou', title: 'Share of found boxes that reach each IoU', svg: svg(W1, a.bottom + 2, s), caption: `Of the boxes that are correct at IoU 0.50, the share whose IoU with the true box reaches the threshold on the horizontal axis (${g.name}, ${nruns(g)}, ${Math.round(mean(R.map(r => r.res.pairs.length)))} boxes per run).${R.length > 1 ? ' The band runs from the lowest to the highest run.' : ''} The value at IoU 0.75 is printed.` };
}
/* 5. Box error against box size, in pixels of the model input. */
function boxError(g) {
  const all = runsWith(g).flatMap(r => r.be), bins = Score.bySize(all, all.length < 400 ? 5 : 20); if (bins.length < 2) return null;
  const S = [['off', 'center offset, median', 0, 0], ['off90', 'center offset, 90th percentile', 1, 2], ['dw', 'width error, median', 2, 1], ['dh', 'height error, median', 3, 3]], vals = bins.flatMap(b => S.map(q => b[q[0]])).filter(v => v > 0), lo = Math.min(.25, 2 ** Math.floor(Math.log2(Math.min(...vals)))), hi = 2 ** Math.ceil(Math.log2(Math.max(...vals, 8))), yt = []; for (let v = lo; v <= hi; v *= 2) yt.push(v);
  const xs = bins.map(b => b.size), xt = [4, 8, 16, 32, 64, 128, 256, 512].filter(v => v >= Math.min(...xs) / 1.5 && v <= Math.max(...xs) * 1.5), a = axes({ x0: 40, y0: 8, w: W1 - 50, h: 138, x: { lo: Math.min(...xs) / 1.25, hi: Math.max(...xs) * 1.25, ticks: xt, label: 'Size of the true box, √(width × height) (px)', log: true }, y: { lo, hi, ticks: yt, label: 'Box error (px)', grid: true, log: true, pad: 30 } });
  let s = a.s; S.forEach(([k, , d, m], i) => { const c = HUE[i]; s += path(bins.map(b => [a.X(b.size), a.Y(Math.max(lo, b[k]))]), c, d); bins.forEach(b => { s += mark(m, a.X(b.size), a.Y(Math.max(lo, b[k])), c, 2.2, i === 1); }); });
  const k = key(S.map(([, label, d, m], i) => ({ label, color: HUE[i], dash: d, shape: m, open: i === 1 })), 14, a.bottom + 12, W1 - 20);
  return { id: 'box-error-by-size', title: 'Box error against box size', svg: svg(W1, k.bottom + 2, s + k.s), caption: `Error of the boxes that are correct at IoU 0.50, against the size of the true box, both in pixels of the model input (${g.name}, ${nruns(g)}, ${all.length} boxes). Each point is one size bin with at least ${all.length < 400 ? 5 : 20} boxes. Both axes are logarithmic.` };
}
/* 6. Error types at IoU 0.50 and 0.75. */
const TYPES = [['loc', 'Loose box'], ['cls', 'Wrong class'], ['both', 'Loose box and wrong class'], ['dupe', 'Duplicate'], ['bkg', 'On background'], ['miss', 'Missed defect']];
function errorTypes(g, conf) {
  const R = runsWith(g), W = 360, left = 118, pw = (W - left - 30) / 2, h = TYPES.length * 15, v = ti => TYPES.map(([k]) => mean(R.map(r => r.err[ti][k]))), top = Math.max(1, ...v(0), ...v(5)), tk = ticks(0, top, 3), hi = Math.max(top, tk[tk.length - 1]);
  let s = ''; [[0, 'IoU 0.50'], [5, 'IoU 0.75']].forEach(([ti, name], p) => { const x0 = left + p * (pw + 22), a = axes({ x0, y0: 22, w: pw, h, x: { lo: 0, hi: hi * 1.18, ticks: tk, label: p ? '' : '' }, y: { lo: TYPES.length - .5, hi: -.5, ticks: TYPES.map((_, i) => i), cats: TYPES.map(t => t[1]), hide: p > 0 } }); s += a.s + txt(x0, 14, name, { size: 9 }); v(ti).forEach((n, i) => { s += `<rect x="${f(x0)}" y="${f(a.Y(i) - 4.5)}" width="${f(Math.max(n ? .8 : 0, a.X(n) - x0))}" height="9" fill="#0072B2"/>` + txt(a.X(n) + 3, a.Y(i) + 2.6, n >= 100 ? Math.round(n) : +n.toFixed(1), { size: 7 }); }); });
  s += txt(left + pw + 11, 22 + h + 25, R.length > 1 ? 'Boxes or defects, mean per run' : 'Boxes or defects', { size: 9, anchor: 'middle' });
  return { id: 'error-types', title: 'What goes wrong at IoU 0.50 and at 0.75', svg: svg(W, 22 + h + 31, s), caption: `Number of errors of each type among boxes with a confidence of at least ${conf}, at IoU 0.50 and at IoU 0.75 (${g.name}, ${nruns(g)}). The types follow the definitions of TIDE (Bolya et al., 2020). These are counts and not TIDE's AP gains, so they cannot be compared with tidecv output.` };
}
/* 7. Precision against recall. */
function prCurve(g) {
  const R = runsWith(g), rec = Array.from({ length: 101 }, (_, i) => i / 100), a = axes({ x0: 40, y0: 8, w: W1 - 50, h: 138, x: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'Recall', fmt: v => v.toFixed(2) }, y: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'Precision, mean over classes', grid: true, fmt: v => v.toFixed(2), pad: 30 } });
  let s = a.s; const L = [[0, 'IoU 0.50'], [5, 'IoU 0.75'], [8, 'IoU 0.90']]; L.forEach(([ti], k) => { const q = rec.map((_, i) => mean(R.flatMap(r => r.res.classes.map(c => r.res.pr[c][ti][i])))); s += path(rec.map((r, i) => [a.X(r), a.Y(q[i])]), HUE[k], k, 1.4); });
  const k = key(L.map(([, label], i) => ({ label, color: HUE[i], dash: i })), 40, a.bottom + 12, W1 - 50);
  return { id: 'precision-recall', title: 'Precision against recall', svg: svg(W1, k.bottom + 2, s + k.s), caption: `Precision against recall at three IoU thresholds, mean over classes${R.length > 1 ? ' and runs' : ''} (${g.name}, ${nruns(g)}). The curves are the 101-point curves that AP is the mean of.` };
}
/* 8. What each true class is detected as. */
function confusion(g, names, conf) {
  const R = runsWith(g), cl = R[0].res.classes, cols = [...cl, 'miss'], cell = Math.min(26, (W1 - 100) / cols.length), left = W1 - 6 - cell * cols.length, tot = c => R.reduce((n, r) => n + cols.reduce((m, k) => m + (r.conf.get(c + '>' + k) || 0), 0), 0), val = (c, k) => R.reduce((n, r) => n + (r.conf.get(c + '>' + k) || 0), 0) / (tot(c) || 1);
  let s = ''; cl.forEach((c, i) => { s += txt(left - 5, 12 + i * cell + cell / 2 + 2.6, cname(names, c), { anchor: 'end' }); cols.forEach((k, j) => { const v = val(c, k), sh = Math.round(255 - v * 200); s += `<rect x="${f(left + j * cell)}" y="${f(12 + i * cell)}" width="${f(cell)}" height="${f(cell)}" fill="rgb(${sh},${Math.round(255 - v * 141)},${Math.round(255 - v * 77)})" stroke="#fff" stroke-width="0.6"/>` + txt(left + j * cell + cell / 2, 12 + i * cell + cell / 2 + 2.5, Math.round(v * 100), { size: 7, anchor: 'middle', fill: v > .55 ? '#fff' : INK }); }); });
  const y = 12 + cl.length * cell; cols.forEach((k, j) => { s += txt(left + j * cell + cell / 2 + 2.5, y + 6, k === 'miss' ? 'not found' : cname(names, k), { anchor: 'end', rot: -90 }); }); const drop = Math.max(...cols.map(k => wide(k === 'miss' ? 'not found' : cname(names, k))));
  s += txt(left + cell * cols.length / 2, y + drop + 19, 'Detected as', { size: 9, anchor: 'middle' }) + txt(9, 12 + cl.length * cell / 2, 'True class', { size: 9, anchor: 'middle', rot: -90 });
  return { id: 'class-confusion', title: 'What each class is detected as', svg: svg(W1, y + drop + 24, s), caption: `For every true defect, the class of the best overlapping box (IoU of at least 0.50, confidence of at least ${conf}), as a percentage of the defects of that class (${g.name}, ${nruns(g)}). The last column is defects with no such box.` };
}
/* 9. How often a box of a given confidence is correct. */
function reliability(g) {
  const R = runsWith(g), edges = Array.from({ length: 11 }, (_, i) => i / 10), rows = [[0, 'correct at IoU 0.50'], [5, 'correct at IoU 0.75']].map(([ti]) => edges.slice(0, 10).map((lo, i) => { let n = 0, ok = 0; R.forEach(r => r.dt.forEach(d => { if (d.score >= lo && (d.score < edges[i + 1] || i === 9)) { n++; if (r.res.match[ti].dets.has(d)) ok++; } })); return n >= 10 ? [lo + .05, ok / n, n] : null; }).filter(Boolean));
  if (rows[0].length < 2) return null; const a = axes({ x0: 40, y0: 8, w: W1 - 50, h: 138, x: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'Confidence of the box', fmt: v => v.toFixed(2) }, y: { lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], label: 'Share of boxes that are correct', grid: true, fmt: v => v.toFixed(2), pad: 30 } });
  let s = a.s + line(a.X(0), a.Y(0), a.X(1), a.Y(1), GREY, .6, '2 2'); rows.forEach((q, k) => { s += path(q.map(p => [a.X(p[0]), a.Y(p[1])]), HUE[k], k); q.forEach(p => { s += mark(k, a.X(p[0]), a.Y(p[1]), HUE[k], 2.3, k === 1); }); });
  const k = key([{ label: 'correct at IoU 0.50', color: HUE[0], dash: 0, shape: 0 }, { label: 'correct at IoU 0.75', color: HUE[1], dash: 1, shape: 1, open: true }], 40, a.bottom + 12, W1 - 50);
  return { id: 'confidence-and-correctness', title: 'How often a box of a given confidence is correct', svg: svg(W1, k.bottom + 2, s + k.s), caption: `Share of predicted boxes that are correct, in ten bins of confidence (${g.name}, ${nruns(g)}). Bins with fewer than 10 boxes are left out. On the dotted line the confidence would equal the share that is correct.` };
}
/* 10. Training curves from results.csv. */
function training(groups) {
  groups = groups.map(g => ({ ...g, logs: g.runs.filter(r => r.log).map(r => r.log) })).filter(g => g.logs.length); if (!groups.length) return null;
  const maxE = Math.max(...groups.flatMap(g => g.logs.map(l => l.epoch.length))), P = [['Box loss', [['trainBox', 'training', 0], ['valBox', 'validation', 1]]], ['Class loss', [['trainCls', 'training', 0], ['valCls', 'validation', 1]]], ['Validation score', [['map50', 'mAP50', 0], ['map', 'mAP50-95', 1]]]], pw = (W2 - 3 * 44 - 8) / 3; let s = '';
  P.forEach(([name, series], p) => { const all = groups.flatMap(g => g.logs.flatMap(l => series.flatMap(q => (l[q[0]] || []).filter(Number.isFinite)))); if (!all.length) return; const hi = p === 2 ? 1 : quantile(all, .995) * 1.05, tk = p === 2 ? [0, .25, .5, .75, 1] : ticks(0, hi, 4), x0 = 40 + p * (pw + 44), a = axes({ x0, y0: 24, w: pw, h: 120, x: { lo: 0, hi: maxE, ticks: ticks(0, maxE, 4), label: 'Epoch' }, y: { lo: 0, hi: Math.max(hi, tk[tk.length - 1]), ticks: tk, grid: true } });
    s += a.s + letter(x0 - 30, 14, 'abc'[p]) + txt(x0, 14, name, { size: 9 });
    groups.forEach((g, k) => series.forEach(([col, , d]) => { const L = g.logs.filter(l => l[col]); if (!L.length) return; const top = a.Y(Math.max(hi, tk[tk.length - 1])), pt = (l, i) => [a.X(i + 1), Math.max(top, a.Y(l[col][i]))]; if (L.length > 1) L.forEach(l => { s += path(l.epoch.map((_, i) => pt(l, i)), HUE[k % HUE.length], d, .5, .35); }); const n = Math.min(...L.map(l => l.epoch.length)); s += path(Array.from({ length: n }, (_, i) => [a.X(i + 1), Math.max(top, a.Y(mean(L.map(l => l[col][i]))))]), HUE[k % HUE.length], d, 1.2); })); });
  const k = key([...groups.map((g, i) => ({ label: g.name, box: HUE[i % HUE.length], color: HUE[i % HUE.length] })), { label: 'solid: training loss (a, b), mAP50 (c)', color: INK, dash: 0 }, { label: 'dashed: validation loss (a, b), mAP50-95 (c)', color: INK, dash: 1 }], 40, 24 + 120 + 38, W2 - 50);
  return { id: 'training-curves', title: 'Training curves', svg: svg(W2, k.bottom + 2, s + k.s), caption: `Loss and validation score at every epoch, from results.csv (${groups.map(g => `${g.name}: ${g.logs.length === 1 ? 'one run' : g.logs.length + ' runs'}`).join('; ')}). ${groups.some(g => g.logs.length > 1) ? 'Thick lines are means over the runs and thin lines are single runs. ' : ''}The scores in (c) are on the validation set, as Ultralytics computes them, and not on the test set.` };
}
/* 11. One point per run, with mean and standard deviation. values(run) gives [mAP50-95, mAP50] or null. */
function seeds(groups, values, source) {
  groups = groups.map(g => ({ ...g, v: g.runs.map(values).filter(Boolean) })).filter(g => g.v.length); if (!groups.length) return null;
  const n = groups.length, W = n > 3 ? W2 : W1, pw = (W - 2 * 40 - 14) / 2; let s = '';
  [['mAP50-95', 0], ['mAP50', 1]].forEach(([name, j], p) => { const all = groups.flatMap(g => g.v.map(v => v[j])), span = Math.max(.02, Math.max(...all) - Math.min(...all)), lo = Math.max(0, Math.min(...all) - span * .25), hi = Math.min(1, Math.max(...all) + span * .25), x0 = 40 + p * (pw + 44), a = axes({ x0, y0: 24, w: pw, h: 120, x: { lo: -.5, hi: n - .5, cats: groups.map(g => g.name), ticks: [] }, y: { lo, hi, ticks: ticks(lo, hi, 5).filter(t => t >= lo && t <= hi), grid: true, fmt: v => v.toFixed(span < .12 ? 3 : 2), pad: 30 } });
    s += a.s + letter(x0 - 30, 14, 'ab'[p]) + txt(x0, 14, name, { size: 9 });
    groups.forEach((g, k) => { const v = g.v.map(q => q[j]), m = mean(v), d = v.length > 1 ? sd(v) : 0, X = a.X(k), c = HUE[k % HUE.length], step = Math.min(3.2, pw / n * .3 / Math.max(1, v.length)); v.forEach((y, i) => { s += mark(k, X - 3 - (v.length - 1 - i) * step, a.Y(y), c, 1.8, true); }); if (d) s += line(X + 8, a.Y(Math.min(hi, m + d)), X + 8, a.Y(Math.max(lo, m - d)), INK, .9); s += line(X + 3.5, a.Y(m), X + 12.5, a.Y(m), INK, 1.6); }); });
  const turn = groups.some(g => wide(g.name, 7) > pw / n - 3), bottom = 24 + 120 + (turn ? 12 + Math.max(...groups.map(g => wide(g.name, 7))) * .58 : 16);
  return { id: 'runs-and-seeds', title: 'Every run, with mean and standard deviation', svg: svg(W, bottom + 2, s), caption: `${source}. Open markers are single runs (${groups.map(g => `${g.name}: n = ${g.v.length}`).join('; ')}). The thick tick is the mean and the bar is one standard deviation over the runs. The vertical axes do not start at zero.` };
}
/* How fast each model gets to its final validation score. */
function convergence(groups) {
  groups = groups.map(g => ({ ...g, logs: g.runs.filter(r => r.log).map(r => r.log).filter(l => l.map[l.last] > 0) })).filter(g => g.logs.length); if (!groups.length) return null;
  const maxE = Math.max(...groups.flatMap(g => g.logs.map(l => l.epoch.length))), curves = groups.map(g => { const n = Math.min(...g.logs.map(l => l.epoch.length)); return Array.from({ length: n }, (_, i) => mean(g.logs.map(l => l.map[i] / l.map[l.last]))); });
  const top = Math.max(1.1, Math.ceil(Math.max(...curves.flat().filter(Number.isFinite)) * 10) / 10), a = axes({ x0: 42, y0: 10, w: W1 - 54, h: 120, x: { lo: 0, hi: maxE, ticks: ticks(0, maxE, 4), label: 'Epoch' }, y: { lo: 0, hi: top, ticks: [0, .25, .5, .75, 1], grid: true, label: 'Share of final mAP50-95', pad: 30 } });
  let s = a.s + line(a.X(0), a.Y(.95), a.X(maxE), a.Y(.95), GREY, .7, '3 2') + txt(a.X(maxE), a.Y(.95) + 9, '95 %', { size: 7, anchor: 'end', fill: GREY });
  curves.forEach((c, k) => { s += path(c.map((v, i) => [a.X(i + 1), a.Y(Math.min(top, Math.max(0, v)))]), HUE[k % HUE.length], k, 1.2); const e = c.findIndex(v => v >= .95); if (e >= 0) s += mark(k, a.X(e + 1), a.Y(Math.min(top, c[e])), HUE[k % HUE.length], 2.6); });
  const kk = key(groups.map((g, i) => ({ label: g.name, color: HUE[i % HUE.length], dash: i, shape: i })), 42, a.bottom + 10, W1 - 50);
  return { id: 'convergence', title: 'How fast the validation score is reached', svg: svg(W1, kk.bottom + 2, s + kk.s), caption: `mAP50-95 on the validation set at every epoch, as a share of its value at the last epoch (${groups.map(g => `${g.name}: ${g.logs.length === 1 ? 'one run' : g.logs.length + ' runs'}`).join('; ')}). ${groups.some(g => g.logs.length > 1) ? 'Each run is divided by its own last value, and lines are means over the runs. ' : ''}The marker is the first epoch at which the line reaches 95 % of the last value. Values come from results.csv.` };
}
return { apCurve, scorePair, foundPlaced, iouShare, boxError, errorTypes, prCurve, confusion, reliability, training, convergence, seeds, TYPES };
})();
if (typeof module !== 'undefined') module.exports = Plot;
