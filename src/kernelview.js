/* ---------- Watch the kernel ----------
   One convolution of one block at work: the kernel's footprint sliding over the image, the numbers under it, the sum it
   makes, and the output map filling in, one pixel per position. With a trained model in the Image tab the numbers are the
   model's own (input map, weights and bias read from the ONNX file, and the sum checked against the model's output).
   Without one, the input is the image itself (or the image shrunk to the map's size) and the weights are a demo filter. */
const KV = { id: null, path: '', back: 'net', data: null, busy: '', err: '', co: 0, ci: 'auto', pos: 0, timer: null, speed: 'medium', demo: 'edges', out: null, outMax: 1 };
const DEMOS = {
  edges: ['Edge finder', [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]],
  vertical: ['Vertical edges', [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]],
  horizontal: ['Horizontal edges', [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]],
  blur: ['Blur', [[1, 2, 1], [2, 4, 2], [1, 2, 1]].map(r => r.map(v => v / 16))],
};
const silu = v => v / (1 + Math.exp(-v));
/* the convolutions of a block, from YOLOscope's own picture of its inside */
function kernelConvs(n) {
  const out = [], walk = ops => ops.forEach(o => { if (o.kind === 'conv' && o.k && o.path) out.push(o); if (o.kids) walk(o.kids); });
  try { walk(B.interior(G(), n.id, ev).ops); } catch { } return out;
}
const kernelable = n => n && !B.M[n.module].measured && n.module !== 'Backbone' && kernelConvs(n).length > 0;
function openKernel(id, path) {
  const n = G().nodes.find(x => x.id === id); if (!kernelable(n)) return say('This block has no convolution to watch.', true);
  kernelStop(); const convs = kernelConvs(n);
  if (learn() && !path) path = convs[0].path;
  KV.id = id; KV.path = path && convs.some(c => c.path === path) ? path : convs[0].path; KV.back = S.view === 'kernel' ? KV.back : S.view; KV.data = null; KV.err = ''; KV.pos = 0; KV.ci = 'auto';
  S.sel = id; S.view = 'kernel'; draw(); panel(); kernelLoad();
}
function kernelBack() { kernelStop(); const v = KV.back && KV.back !== 'kernel' ? KV.back : 'net'; S.view = v; v === '3d' || v === 'photo' ? setView(v) : (draw(), panel()); }
function kernelStop() { if (KV.timer) { clearInterval(KV.timer); KV.timer = null; } }

/* what the selected convolution does, from YOLOscope, and where its input comes from */
function kernelOp() {
  const n = G().nodes.find(x => x.id === KV.id), op = kernelConvs(n).find(c => c.path === KV.path);
  return { n, op, i: B.at(G(), KV.id) };
}
async function kernelLoad() {
  const { n, op, i } = kernelOp(); if (!op) return; I.open();
  const m = I.st.model, ready = m && I.st.res && I.st.img, same = ready ? I.sameNetwork() : null;
  if (ready && same !== false) {
    KV.busy = 'Reading this convolution from the model'; kernelDraw();
    try {
      const r = await I.call('kernel', { block: i, path: op.path });
      const [C, H, W] = r.inDims, [CO, HO, WO] = r.outDims;
      KV.data = { real: true, name: m.name, sample: m.sample, C, H, W, x: r.input, CO, HO, WO, ref: r.output, w: r.w, k: r.wDims[2], kw: r.wDims[3], cpg: r.wDims[1], b: r.b, s: r.stride[0], pad: r.pads[0], padL: r.pads[1], d: r.dil[0], group: r.group, act: !/\.2$|plain/.test(op.path + op.title) };
    } catch (e) { KV.err = e.message; KV.data = null; }
    KV.busy = '';
  }
  if (!KV.data) try { KV.data = kernelDemo(n, op, i, ready && same === false); } catch (e) { KV.err = e.message; KV.busy = ''; return kernelDraw(); }
  const d = KV.data; KV.co = d.real ? bestChannel(d) : 0; KV.pos = kernelStart(d); kernelCompute(); kernelDraw();
}
function kernelDemo(n, op, i, other) {
  const lb = I.input(), size = S.img, ins = n.from.map(f => f === B.INPUT ? null : ev.nodes[f]), first = n.from[0] === B.INPUT && op === kernelConvs(n)[0];
  const k = op.k, s = op.s || 1, inShape = first ? [3, size, size] : (() => { const o = op.from?.[0], src = o != null ? null : null; return ins[0]?.out || [1, size, size]; })();
  let C, H, W, x;
  if (first) { C = 3; H = lb.h || size; W = lb.w || size; x = lb.data; }
  else {
    const Hm = inShape[1], Wm = inShape[2], stride = Math.max(1, Math.round(size / Hm)), a = V.averaged(lb, stride); C = 1; H = a.h; W = a.w; x = new Float32Array(H * W);
    for (let p = 0; p < H * W; p++) x[p] = (a.data[4 * p] + a.data[4 * p + 1] + a.data[4 * p + 2]) / (3 * 255);
  }
  const demo = DEMOS[KV.demo] || DEMOS.edges, wk = k === 3 ? demo[1] : Array.from({ length: k }, (_, r) => Array.from({ length: k }, (_, c) => (r === (k >> 1) && c === (k >> 1) ? 1 : 0)));
  const w = new Float32Array(C * k * k); for (let c = 0; c < C; c++) for (let r = 0; r < k; r++) for (let q = 0; q < k; q++) w[c * k * k + r * k + q] = wk[r][q] / (first ? 3 : 1);
  const pad = Math.floor(k / 2), HO = Math.floor((H + 2 * pad - k) / s) + 1, WO = Math.floor((W + 2 * pad - k) / s) + 1;
  return { real: false, other, first, C, H, W, x, CO: 1, HO, WO, ref: null, w, k, kw: k, cpg: C, b: new Float32Array([0]), s, pad, padL: pad, d: 1, group: 1, act: true, demoName: k === 3 ? demo[0] : 'Pass-through (1 × 1)' };
}
/* where to start: at the chosen defect of the Image tab, or in the middle of the image */
function kernelStart(d) {
  const L = I.st.labels?.[I.st.sel], f = I.st.img ? I.input().fit : null; let fx = .5, fy = .5;
  if (L && f) { fx = (f.left + (L.x0 + L.x1) / 2 * f.r) / f.iw; fy = (f.top + (L.y0 + L.y1) / 2 * f.r) / f.ih; }
  const oy = Math.max(0, Math.min(d.HO - 1, Math.floor(fy * d.HO) - 1)), ox = Math.max(0, Math.min(d.WO - 1, Math.floor(fx * d.WO) - 3)); return oy * d.WO + ox;
}
/* the output channel with the most going on, so the first view is not a flat map */
function bestChannel(d) { const n = d.HO * d.WO; let best = 0, bv = -1; for (let c = 0; c < d.CO; c++) { let a = 0, b = 0; for (let p = c * n; p < c * n + n; p++) { a += d.ref[p]; b += d.ref[p] * d.ref[p]; } const v = b / n - (a / n) ** 2; if (v > bv) { bv = v; best = c; } } return best; }
const kIn = (d, c, y, x) => y < 0 || x < 0 || y >= d.H || x >= d.W ? 0 : d.x[c * d.H * d.W + y * d.W + x];
const kW = (d, co, cr, r, q) => d.w[((co * d.cpg + cr) * d.k + r) * d.kw + q];
const kGroup = (d, co) => { const per = d.CO / d.group, g = Math.floor(co / per); return [g * d.cpg, g * d.cpg + d.cpg]; };
/* the whole output channel, as the sum before the activation */
function kernelCompute() {
  const d = KV.data, co = KV.co, out = new Float32Array(d.HO * d.WO), [c0, c1] = kGroup(d, co), bias = d.b ? d.b[co] : 0;
  for (let oy = 0; oy < d.HO; oy++) for (let ox = 0; ox < d.WO; ox++) {
    let t = bias; const y0 = oy * d.s - d.pad, x0 = ox * d.s - d.padL;
    for (let c = c0; c < c1; c++) for (let r = 0; r < d.k; r++) { const y = y0 + r * d.d; if (y < 0 || y >= d.H) continue; for (let q = 0; q < d.kw; q++) { const x = x0 + q * d.d; if (x < 0 || x >= d.W) continue; t += kW(d, co, c - c0, r, q) * d.x[c * d.H * d.W + y * d.W + x]; } }
    out[oy * d.WO + ox] = t;
  }
  KV.out = out; let mx = 1e-6; for (const v of out) { const a = Math.abs(d.act ? silu(v) : v); if (a > mx) mx = a; } KV.outMax = mx;
  if (d.real) { const n = d.HO * d.WO; let e = 0; for (let p = 0; p < n; p++) e = Math.max(e, Math.abs(out[p] - d.ref[co * n + p])); KV.check = e; } else KV.check = null;
}
/* the sum at one position, split by input channel */
function kernelAt(pos) {
  const d = KV.data, co = KV.co, oy = Math.floor(pos / d.WO), ox = pos % d.WO, [c0, c1] = kGroup(d, co), y0 = oy * d.s - d.pad, x0 = ox * d.s - d.padL, per = [];
  for (let c = c0; c < c1; c++) { let t = 0; for (let r = 0; r < d.k; r++) for (let q = 0; q < d.kw; q++) t += kW(d, co, c - c0, r, q) * kIn(d, c, y0 + r * d.d, x0 + q * d.d); per.push([c, t]); }
  return { oy, ox, y0, x0, per, c0, c1 };
}

function kernelHTML() {
  const { n, op, i } = kernelOp(), d = KV.data; if (!n || !op) return '<p>Choose a block with a convolution.</p>';
  const convs = kernelConvs(n), title = `Block ${i}, ${n.module}${convs.length > 1 || op.path !== 'conv' ? ` · ${op.path.replace(/\.conv$/, '')}` : ''}`;
  let o = `<div class="kv-top"><button data-k="back">‹ Back</button><b>${esc(title)}</b>${!learn() && convs.length > 1 ? `<select id="kpath" aria-label="Which convolution">${convs.map(c => `<option value="${esc(c.path)}"${c.path === KV.path ? ' selected' : ''}>${esc(c.path.replace(/\.conv$/, ''))}: ${c.k} × ${c.k}${c.s > 1 ? `, stride ${c.s}` : ''}</option>`).join('')}</select>` : ''}</div>`;
  if (KV.busy) return o + `<p class="dim">${esc(KV.busy)}…</p>`;
  if (!d) return o + (KV.err ? `<div class="alert">${esc(KV.err)}</div>` : '<p class="dim">Loading…</p>');
  const pos = Math.min(KV.pos, d.HO * d.WO - 1), A = kernelAt(pos), shown = KV.ci === 'auto' ? A.per.reduce((a, b) => Math.abs(b[1]) > Math.abs(a[1]) ? b : a)[0] : Math.min(+KV.ci, A.c1 - 1);
  const mine = A.per.find(p => p[0] === shown)[1], rest = A.per.reduce((t, p) => t + p[1], 0) - mine, bias = d.b ? d.b[KV.co] : 0, total = mine + rest + bias, after = d.act ? silu(total) : total;
  const inStride = S.img / d.H, foot = Math.round(((d.k - 1) * d.d + 1) * inStride), f = v => Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
  o += `<p class="small kv-src">${d.real ? `Real numbers from <b>${esc(d.name)}</b>${d.sample ? ' (the practice model, trained on drawn boards)' : ''}: its input map, weights and bias.${KV.check !== null ? ` YOLOscope's sums match the model's own output (largest difference ${KV.check.toExponential(1)}).` : ''}` : `Demo numbers. ${d.first ? 'The input is your image itself' : 'The input is your image shrunk to the size of this map, not a real feature map'}, and the weights are a demo filter (${esc(d.demoName)}).${d.other ? ' The model in the Image tab is a different network from this one.' : ` For the real numbers, run a trained model in the Image tab.`}`}</p>`;
  if (!d.real) o += `<div class="row">${I.st.model ? '' : '<button data-k="practice">Use the practice model for real numbers</button>'}${d.k === 3 ? `<select id="kdemo" aria-label="Demo filter">${Object.entries(DEMOS).map(([k, v]) => `<option value="${k}"${k === KV.demo ? ' selected' : ''}>${v[0]}</option>`).join('')}</select>` : ''}</div>`;
  o += `<div class="row kv-ctl"><button data-k="play">${KV.timer ? 'Pause' : 'Play'}</button><button data-k="step" aria-label="Next position">›</button><input type="range" id="kpos" aria-label="Kernel position" min="0" max="${d.HO * d.WO - 1}" value="${pos}"><select id="kspeed" aria-label="Speed">${[['slow', 'Slow'], ['medium', 'Medium'], ['fast', 'Fast']].map(([k, t]) => `<option value="${k}"${KV.speed === k ? ' selected' : ''}>${t}</option>`).join('')}</select></div>`;
  o += `<p class="small">${d.k} × ${d.kw} kernel, stride ${d.s}, padding ${d.pad}${d.group > 1 ? `, ${d.group} groups` : ''}: ${d.C} × ${d.H} × ${d.W} in, ${d.CO} × ${d.HO} × ${d.WO} out. One step covers <b>${foot} × ${foot} px</b> of the image.</p>`;
  o += `<div class="kv-grid"><figure><canvas id="kimg" width="420" height="420" role="img" aria-label="The image with the kernel's footprint at row ${A.oy + 1}, column ${A.ox + 1}"></canvas><figcaption id="kcap"></figcaption></figure>`;
  const R = d.k + 4, half = Math.floor((R - d.k) / 2), wy = A.y0 - half, wx = A.x0 - half;
  let win = ''; for (let r = 0; r < R; r++) for (let q = 0; q < R; q++) { const y = wy + r, x = wx + q, inK = y >= A.y0 && y < A.y0 + d.k && x >= A.x0 && x < A.x0 + d.kw, out = y < 0 || x < 0 || y >= d.H || x >= d.W; win += `<span class="${inK ? 'in' : ''}${out ? ' pad' : ''}">${out ? '0' : f(kIn(d, shown, y, x))}</span>`; }
  let wts = ''; for (let r = 0; r < d.k; r++) for (let q = 0; q < d.kw; q++) wts += `<span>${f(kW(d, KV.co, shown - A.c0, r, q))}</span>`;
  const C = A.c1 - A.c0;
  o += `<div><p class="small kv-h">Input channel ${shown + 1} of ${d.C} around the kernel ${!learn() && C > 1 ? `<select id="kci" aria-label="Input channel"><option value="auto"${KV.ci === 'auto' ? ' selected' : ''}>the one that adds most here</option>${Array.from({ length: C }, (_, c) => `<option value="${A.c0 + c}"${+KV.ci === A.c0 + c && KV.ci !== 'auto' ? ' selected' : ''}>channel ${A.c0 + c + 1}</option>`).join('')}</select>` : ''}</p><div class="kv-win" style="grid-template-columns:repeat(${R},minmax(0,1fr))">${win}</div>
  <p class="small kv-h">Kernel weights for this channel</p><div class="kv-w" style="grid-template-columns:repeat(${d.kw},auto)">${wts}</div>
  <p class="num small kv-sum">${d.k * d.kw <= 9 ? `This channel: ${A.per.length ? Array.from({ length: d.k * d.kw }, (_, j) => `${f(kIn(d, shown, A.y0 + Math.floor(j / d.kw) * d.d, A.x0 + (j % d.kw) * d.d))}×${f(kW(d, KV.co, shown - A.c0, Math.floor(j / d.kw), j % d.kw))}`).join(' + ') : ''} = <b>${f(mine)}</b><br>` : `This channel: <b>${f(mine)}</b><br>`}${C > 1 ? `The other ${C - 1} channel${C > 2 ? 's' : ''}: ${f(rest)}<br>` : ''}${bias ? `Bias: ${f(bias)}<br>` : ''}Sum: <b>${f(total)}</b>${d.act ? ` → SiLU → <b>${f(after)}</b>` : ''}<br><span class="dim">goes to row ${A.oy + 1}, column ${A.ox + 1} of output channel ${KV.co + 1}${d.real ? ` (the model's own: ${f(d.act ? silu(d.ref[KV.co * d.HO * d.WO + pos]) : d.ref[KV.co * d.HO * d.WO + pos])})` : ''}.</span></p></div>`;
  o += `<figure><canvas id="kout" width="300" height="300" role="img" aria-label="Output channel ${KV.co + 1}, filled up to row ${A.oy + 1}"></canvas><figcaption>The next map, output channel ${KV.co + 1} of ${d.CO}${!learn() && d.CO > 1 ? ` <select id="kco" aria-label="Output channel">${Array.from({ length: d.CO }, (_, c) => `<option value="${c}"${c === KV.co ? ' selected' : ''}>${c + 1}</option>`).join('')}</select>` : ''}: each pixel is one position of the kernel. Bright = strong.</figcaption></figure></div>`;
  if (learn()) o += `<p class="dim small">The kernel multiplies the numbers under it by its <button class="term" data-term="kernel">weights</button>, adds them up, and the result becomes one pixel of the next <button class="term" data-term="feature-map">feature map</button>. With <button class="term" data-term="stride">stride</button> ${d.s} it moves ${d.s} cell${d.s > 1 ? 's' : ''} at a time${d.s > 1 ? ', so the next map is smaller' : ''}.</p>`;
  return o;
}
function kernelDraw() {
  const el = $('kview'); if (!el || S.view !== 'kernel') return;
  const f = document.activeElement?.id; el.innerHTML = kernelHTML(); if (f && $(f)) $(f).focus({ preventScroll: true });
  kernelPaint();
}
/* repaint only the pictures and the numbers, while playing */
function kernelPaint() {
  const d = KV.data; if (!d || !$('kimg')) return; const pos = Math.min(KV.pos, d.HO * d.WO - 1), oy = Math.floor(pos / d.WO), ox = pos % d.WO;
  const c = $('kimg'), x = c.getContext('2d'), pic = I.pic(), Wp = c.width, ps = S.img / d.H, foot = ((d.k - 1) * d.d + 1) * ps;
  /* a close-up around the kernel when its footprint is small, with the whole image in the corner */
  const span = Math.min(S.img, Math.max(48, foot * 8)), cx = (ox * d.s - d.padL) * ps + foot / 2, cy = (oy * d.s - d.pad) * ps + foot / 2;
  const sx = Math.max(0, Math.min(S.img - span, cx - span / 2)), sy = Math.max(0, Math.min(S.img - span, cy - span / 2)), sc = Wp / span; KV.zoom = S.img / span;
  x.imageSmoothingEnabled = span > Wp; x.clearRect(0, 0, Wp, Wp); x.drawImage(pic, sx, sy, span, span, 0, 0, Wp, Wp);
  const cell = ps * sc; if (cell >= 5) { x.strokeStyle = 'rgba(255,255,255,.25)'; x.lineWidth = 1; x.beginPath(); const g0 = Math.floor(sx / ps), g1 = Math.ceil((sx + span) / ps), h0 = Math.floor(sy / ps), h1 = Math.ceil((sy + span) / ps); for (let q = g0; q <= g1; q++) { const X = (q * ps - sx) * sc; x.moveTo(X, 0); x.lineTo(X, Wp); } for (let q = h0; q <= h1; q++) { const Y = (q * ps - sy) * sc; x.moveTo(0, Y); x.lineTo(Wp, Y); } x.stroke(); }
  const bx = ((ox * d.s - d.padL) * ps - sx) * sc, by = ((oy * d.s - d.pad) * ps - sy) * sc, bw = foot * sc, bh = foot * sc;
  x.fillStyle = 'rgba(216,90,48,.25)'; x.fillRect(bx, by, bw, bh); x.strokeStyle = '#ff7043'; x.lineWidth = 3; x.strokeRect(bx, by, bw, bh);
  if (span < S.img) { const m = 96, X0 = Wp - m - 8, Y0 = 8; x.imageSmoothingEnabled = true; x.fillStyle = '#000'; x.fillRect(X0 - 2, Y0 - 2, m + 4, m + 4); x.drawImage(pic, X0, Y0, m, m); x.strokeStyle = '#ff7043'; x.lineWidth = 2; const r = m / S.img; x.strokeRect(X0 + sx * r, Y0 + sy * r, Math.max(3, span * r), Math.max(3, span * r)); }
  const cap = $('kcap'); if (cap) cap.textContent = span < S.img ? `Close-up, ${Math.round(S.img / span)}× zoom (the corner shows where). The box is what the kernel reads now; the grid is the input map, one cell = ${+ps.toFixed(2)} px of the image.` : `The box is what the kernel reads now${cell >= 5 ? `; the grid is the input map, one cell = ${+ps.toFixed(2)} px` : ''}.`;
  const o = $('kout'), y = o.getContext('2d'), img = y.createImageData(d.WO, d.HO), mx = KV.outMax;
  for (let p = 0; p < d.HO * d.WO; p++) { const q = 4 * p; if (p > pos) { img.data[q] = img.data[q + 1] = img.data[q + 2] = 40; img.data[q + 3] = 255; continue; } const v = d.act ? silu(KV.out[p]) : KV.out[p], t = Math.max(0, Math.min(1, v / mx)), u = Math.max(0, Math.min(1, -v / mx)); img.data[q] = 30 + 225 * t + 120 * u; img.data[q + 1] = 30 + 200 * t; img.data[q + 2] = 40 + 60 * t + 40 * u; img.data[q + 3] = 255; }
  const tmp = document.createElement('canvas'); tmp.width = d.WO; tmp.height = d.HO; tmp.getContext('2d').putImageData(img, 0, 0); y.imageSmoothingEnabled = false; y.clearRect(0, 0, o.width, o.height); y.drawImage(tmp, 0, 0, o.width, o.height);
  const cw = o.width / d.WO, ch = o.height / d.HO; y.strokeStyle = '#8b7cff'; y.lineWidth = 2; y.strokeRect(ox * cw, oy * ch, Math.max(cw, 3), Math.max(ch, 3));
}
function kernelTick(steps) { const d = KV.data; if (!d) return; KV.pos = (KV.pos + steps) % (d.HO * d.WO); if (KV.speed === 'fast') kernelPaint(); else kernelDraw(); const r = $('kpos'); if (r) r.value = KV.pos; }
function kernelPlay() {
  if (KV.timer) { kernelStop(); return kernelDraw(); }
  const d = KV.data; if (!d) return; const ms = { slow: 700, medium: 150, fast: 40 }[KV.speed], step = KV.speed === 'fast' ? Math.max(1, Math.ceil(d.WO / 4)) : 1;
  KV.timer = setInterval(() => kernelTick(step), ms); kernelDraw();
}
document.addEventListener('click', e => {
  const b = e.target.closest('#kview button'); if (!b) return; const k = b.dataset.k;
  if (b.dataset.term) return openTerm(b.dataset.term);
  if (k === 'back') kernelBack(); else if (k === 'play') kernelPlay(); else if (k === 'step') { kernelStop(); kernelTick(1); kernelDraw(); }
  else if (k === 'practice') { say('Running the practice model on the practice board…'); I.click({ i: 'trymodel' }); const wait = setInterval(() => { if (I.st.res && I.st.model) { clearInterval(wait); KV.data = null; kernelLoad(); } }, 400); setTimeout(() => clearInterval(wait), 60000); }
});
document.addEventListener('change', e => {
  const t = e.target; if (!t.closest('#kview')) return;
  if (t.id === 'kpath') { openKernel(KV.id, t.value); }
  else if (t.id === 'kspeed') { KV.speed = t.value; if (KV.timer) { kernelStop(); kernelPlay(); } }
  else if (t.id === 'kco') { KV.co = +t.value; kernelCompute(); kernelDraw(); }
  else if (t.id === 'kci') { KV.ci = t.value; kernelDraw(); }
  else if (t.id === 'kdemo') { KV.demo = t.value; KV.data = null; kernelLoad(); }
});
document.addEventListener('input', e => { if (e.target.id === 'kpos') { kernelStop(); KV.pos = +e.target.value; kernelDraw(); } });
