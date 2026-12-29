/* YOLOscope: 2D editor. All model logic lives in the engine above. */
{
const B = Bench, $ = id => document.getElementById(id), KEY = 'yolo-dissection-bench';
const esc = v => String(v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const N = x => Math.round(x).toLocaleString('en-US'), short = m => m.replace('nn.', '').replace('2d', '');
const color = m => B.CATS[B.M[m].cat][1], signed = (x, d) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(d);
const S = { algo: true, hist: new B.History(B.baseline('yolov8')), base: B.baseline('yolov8'), baseName: 'YOLOv8n', img: 640, sel: null, tab: 'block', mode: 'swap', feed: 'next', whole: false, zoom: 0, fused: false, tests: null, importText: '', view: 'net', open: new Set(), led: Ledger.fresh() };
let ev, evBase, downloads = null;
/*ALGO*/
/*REPORT*/
/*BACKBONE*/
/*HELPER*/
/*LEARN*/
/*KERNEL*/
const G = () => S.hist.graph, node = () => G().nodes.find(n => n.id === S.sel);

/* ---------- saving ---------- */
const pack = () => B.saveProject(G(), { base: S.base, baseName: S.baseName, img: S.img, sel: S.sel, ledger: S.led });
function unpack(text) {
  const { graph, meta } = B.loadProject(text), led = Ledger.load(meta.ledger); let base = graph;
  try { base = B.loadProject({ schema: 'yolo-dissection-bench', version: 1, graph: meta.base }).graph; } catch { }
  S.led = led; S.hist = new B.History(graph); S.base = base; S.baseName = String(meta.baseName || 'start'); S.img = [320, 640, 960, 1280].includes(meta.img) ? meta.img : 640;
  S.sel = graph.nodes.some(n => n.id === meta.sel) ? meta.sel : null;
}
const store = () => { if (S.resetting) return; try { localStorage.setItem(KEY, pack()); } catch { } };
const say = (t, bad) => { const s = $('say'); s.textContent = t; s.className = bad ? 'bad' : 'dim'; };

/* ---------- edits ---------- */
function apply(label, fn) {
  try {
    const r = fn(), g = r.graph || r;
    if (!S.hist.do(label, g)) return;
    if (r.ids && r.ids.length) S.sel = r.ids[r.ids.length - 1];
    if (!g.nodes.some(n => n.id === S.sel)) S.sel = null;
    refresh();
    say(ev.ok ? label : `${label}. ${problem()}`, !ev.ok);
  } catch (e) { say(`Not changed: ${e.message}.`, true); panel(); }
}
const problem = () => { const n = G().nodes.findIndex(n => ev.nodes[n.id].errors.length); return n < 0 ? '' : `Block ${n} no longer fits.`; };
function step(dir) { const l = S.hist[dir](); if (!l) return; if (!node()) S.sel = null; refresh(); say(`${dir === 'undo' ? 'Undid' : 'Redid'}: ${l}`); }
function load(graph, base, name) { S.hist = new B.History(graph); S.base = base; S.baseName = name; S.sel = null; S.zoom = 0; refresh(); }

/* ---------- graph drawing ---------- */
const GLYPH = { mine: 'M6 1l1.5 3.4 3.5.4-2.6 2.4.7 3.6L6 9l-3.1 1.8.7-3.6L1 4.8l3.5-.4z', graph: 'M3 3l6 2M3 3l2 6M9 5l-4 4M2 2h2v2H2zM8 4h2v2H8zM4 8h2v2H4z', ultra: 'M2 9h8M3 9V6M5 9V4M7 9V5M9 9V3', conv: 'M1 1h4v4H1zM7 1h4v4H7zM1 7h4v4H1zM7 7h4v4H7z', csp: 'M1 6h3l3-4h4M4 6h7M4 6l3 4h4', light: 'M6 1l5 9H1z', pool: 'M1 2h10L7 7v4H5V7z', route: 'M1 6h8M6 3l3 3-3 3', cnn: 'M1 2h10M3 6h6M5 10h2', attn: 'M6 1v10M1 6h10M2.5 2.5l7 7M9.5 2.5l-7 7', detect: 'M1 4V1h3M8 1h3v3M11 8v3H8M4 11H1V8M4 4h4v4H4z' };
function layout() {
  const g = G(), pos = {}, taken = new Set(), strides = [...new Set(g.nodes.map(n => ev.nodes[n.id].stride).filter(Boolean))].sort((a, b) => a - b);
  let maxBack = 0, prev = 0, lastRow = 0;
  for (const n of g.nodes) {
    if (Bench.isHead(n)) continue;
    if (ev.nodes[n.id].maps) { const rs = ev.nodes[n.id].taps.map(o => strides.indexOf(o.stride)).filter(r => r >= 0), row = rs.length ? Math.min(...rs) : 0, row2 = rs.length ? Math.max(...rs) : 0; let col = Math.max(prev, 0); for (let r = row; r <= row2; r++) taken.add(r + ',' + col); pos[n.id] = { row, row2, col }; prev = col; lastRow = row; maxBack = Math.max(maxBack, col); continue; }
    const src = n.from.map(f => pos[f]).filter(Boolean), s = ev.nodes[n.id].stride, row = s ? strides.indexOf(s) : src[0] ? src[0].row : lastRow;
    let col = Math.max(prev, 0, ...src.map(p => p.col + (p.row === row ? 1 : 0)));
    if (n.section !== 'backbone') col = Math.max(col, maxBack + 1);
    while (taken.has(row + ',' + col)) col++;
    taken.add(row + ',' + col); pos[n.id] = { row, col }; prev = col; lastRow = row;
    if (n.section === 'backbone') maxBack = Math.max(maxBack, col);
  }
  const cols = Math.max(...Object.values(pos).map(p => p.col)) + 1, det = g.nodes[g.nodes.length - 1], dr = det.from.map(f => pos[f]?.row ?? 0);
  pos[det.id] = { row: Math.min(...dr), row2: Math.max(...dr), col: cols };
  return { pos, taken, strides, cols: cols + 1, rows: Math.max(strides.length, 1), split: maxBack + 1 };
}
let lastFit = 1, lastZ = 1; /* zoom 0 = readable default, 'all' = the whole graph */
function draw() {
  document.querySelectorAll('#views button').forEach(b => { b.setAttribute('aria-pressed', b.dataset.view === S.view); if (b.dataset.view === 'inside') b.disabled = !node(); });
  const photo = S.view === 'photo', led = S.view === 'ledger', kv = S.view === 'kernel'; $('kview').hidden = !kv; if (!kv) kernelStop(); $('graph').style.display = photo || led || kv ? 'none' : 'block'; $('photo').hidden = !photo; $('sheet').hidden = true; $('ledger').hidden = !led; $('zoom').hidden = led; const td = S.view === '3d'; $('three').hidden = !td; if (!td) D3.leave();
  if (td) return void D3.show();
  if (kv) { $('photo').hidden = true; $('zoom').hidden = true; return kernelDraw(); }
  if (led) return A.draw();
  if (photo) return I.draw();
  if (S.view === 'inside') { if (node()) return drawInside(); S.view = 'net'; return draw(); }
  drawNet();
}
function drawNet() {
  const g = G(), { pos, taken, strides, cols, rows, split } = layout(), view = $('view'), tall = view.clientWidth < 640;
  const w = tall ? 104 : 88, h = tall ? 58 : 76, cw = tall ? 116 : 101, ch = tall ? 88 : 122, left = tall ? 14 : 74, top = tall ? 66 : 48;
  const place = (row, col) => tall ? [left + row * cw, top + col * ch] : [left + col * cw, top + row * ch];
  const W = left + (tall ? rows : cols) * cw + 14, H = top + (tall ? cols : rows) * ch + (tall ? 64 : 0), P = {};
  for (const n of g.nodes) { const p = pos[n.id], [x, y] = place(p.row, p.col), span = (p.row2 ?? p.row) - p.row; P[n.id] = { ...p, x, y, w: w + (tall ? span * cw : 0), h: h + (tall ? 0 : span * ch) }; }
  let o = '';
  strides.forEach((s, r) => {
    const l = Math.log2(s), t = Number.isInteger(l) ? 'P' + l : '/' + s, [x, y] = place(r, 0), px = S.img / s;
    o += tall ? `<text class="lane t" x="${x + 52}" y="38" text-anchor="middle">${t}</text><text class="lane" x="${x + 52}" y="55" text-anchor="middle">${px}²</text>` : `<text class="lane t" x="16" y="${y + 24}">${t}</text><text class="lane" x="16" y="${y + 42}">${px}²</text>`;
  });
  if (!tall) { const x = left + split * cw - 9; o += `<path d="M${x} 10V${H - 8}" style="stroke:var(--guide)" stroke-dasharray="3 6"/><text class="sec" x="${left}" y="28">Backbone</text><text class="sec" x="${x + 9}" y="28">Neck</text><text class="sec" x="${left + (cols - 1) * cw}" y="28">Heads</text>`; }
  else { const y = top + split * ch - 15; o += `<text class="sec" x="14" y="18">Backbone</text><path d="M8 ${y}H${W - 8}" style="stroke:var(--guide)" stroke-dasharray="3 6"/><text class="sec" x="${W - 14}" y="${y + 15}" text-anchor="end">Neck</text>`; }
  const lanes = {};
  let hot = '';
  for (const n of g.nodes) n.from.forEach((f, k) => {
    if (f === B.INPUT || !P[f]) return;
    const a = P[f], b = P[n.id], det = Bench.isHead(n), row = a.row, sel = f === S.sel || n.id === S.sel; let d, skip = false;
    const same = det || a.row === b.row;
    if (a.row2 !== undefined && !det && b.row >= a.row && b.row <= a.row2 && b.col === a.col + 1) d = tall ? `M${b.x + w / 2} ${a.y + h}V${b.y - 1}` : `M${a.x + w} ${b.y + h / 2}H${b.x - 1}`;
    else if (same) {
      let blocked = false; for (let c = a.col + 1; c < b.col; c++) if (taken.has(row + ',' + c)) blocked = true;
      if (!blocked && b.col > a.col) d = tall ? `M${a.x + w / 2} ${a.y + h}V${b.y - 1}` : `M${a.x + w} ${a.y + h / 2}H${b.x - 1}`;
      else {
        skip = true; const lane = lanes[row] = (lanes[row] || 0) + 1, off = 12 + (lane % 3) * 8;
        if (tall) { const x = a.x - 3 - (lane % 3) * 3; d = `M${a.x} ${a.y + h * .7}H${x}V${b.y + h * .3}H${b.x - 1}`; }
        else { const y = a.y - off, x1 = a.x + w * .7, x2 = det ? b.x + 14 : b.x + w * .3; d = det ? `M${x1} ${a.y}V${y}H${b.x - 1}` : `M${x1} ${a.y}V${y + 6}Q${x1} ${y} ${x1 + 6} ${y}H${x2 - 6}Q${x2} ${y} ${x2} ${y + 6}V${b.y - 1}`; }
      }
    } else if (tall) { const r = b.row > a.row, x1 = r ? a.x + w : a.x, x2 = r ? b.x - 1 : b.x + w + 1; d = b.y - a.y < 4 ? `M${x1} ${a.y + h / 2}H${x2}` : `M${a.x + w / 2} ${a.y + h}C${a.x + w / 2} ${(a.y + h + b.y) / 2} ${b.x + w / 2} ${(a.y + h + b.y) / 2} ${b.x + w / 2} ${b.y - 1}`; }
    else { const dn = b.row > a.row, x1 = a.x + w / 2, x2 = b.x + w / 2, y1 = dn ? a.y + h : a.y, y2 = dn ? b.y - 1 : b.y + h + 1, m = (y1 + y2) / 2; d = `M${x1} ${y1}C${x1} ${m} ${x2} ${m} ${x2} ${y2}`; skip = b.col - a.col > 1; }
    const p = `<path class="e${skip ? ' skip' : ''}${sel ? ' hot' : ''}" d="${d}" marker-end="url(#${sel ? 'ah' : skip ? 'as' : 'an'})"/>`;
    if (sel) hot += p; else o += p;
  });
  o += hot; const total = ev.gflops || 1;
  g.nodes.forEach((n, i) => {
    const p = P[n.id], r = ev.nodes[n.id], share = r.gflops / total, det = Bench.isHead(n);
    const shape = det ? (r.strides ? r.strides.map(s => 'P' + Math.log2(s)).join(' ') : 'no input') : r.maps ? `${r.maps.length} map${r.maps.length > 1 ? 's' : ''}` : r.vector ? `${r.out[0]} numbers` : r.out ? `${r.out[0]}×${r.out[1]}²` : r.errors.length ? 'error' : 'waiting';
    const cls = `b${n.id === S.sel ? ' sel' : ''}${r.errors.length ? ' err' : ''}${r.blocked ? ' off' : ''}`, mid = det && !tall ? p.h / 2 - 34 : 0, y1 = mid + 20, y2 = tall ? y1 : mid + 37, y3 = tall ? 38 : mid + 55;
    o += `<g class="${cls}" data-id="${n.id}" tabindex="0" role="button" aria-label="Block ${i}, ${esc(n.module)}, ${shape}${r.errors.length ? ', has an error' : ''}" transform="translate(${p.x} ${p.y})"><rect class="box" width="${p.w}" height="${p.h}" rx="7" fill="${color(n.module)}" stroke="${r.unused ? '#fff' : 'none'}"${r.unused ? ' stroke-dasharray="2 4"' : ''}/>${tall ? `<text class="t" x="8" y="${y1}" fill="#090d16">${i} ${esc(short(n.module))}</text>` : `<text x="8" y="${y1}" fill="#090d16">${i}</text><text class="t" x="8" y="${y2}" fill="#090d16"${short(n.module).length > 9 ? ' textLength="73" lengthAdjust="spacingAndGlyphs"' : ''}>${esc(short(n.module))}</text>`}${!tall || short(n.module).length + String(i).length < 9 ? `<path d="${GLYPH[B.M[n.module].cat]}" transform="translate(${p.w - 20} ${mid + 9})" fill="none" stroke="#090d16" stroke-width="1.4"/>` : ''}${r.backbone ? `<text x="${tall ? 66 : 8}" y="${y3 + (tall ? 0 : 17)}" fill="#090d16"${!tall && r.backbone.label.length > 11 ? ' textLength="73" lengthAdjust="spacingAndGlyphs"' : ''}>${esc(tall ? r.backbone.label.slice(0, 30) : r.backbone.label)}</text>` : ''}<text x="8" y="${y3}" fill="#090d16">${det && !tall ? shape.replace(/ /g, '') : shape}${tall && r.repeats > 1 ? ' ·' + r.repeats : ''}</text>${!tall && r.repeats > 1 ? `<text x="34" y="${y1}" fill="#090d16">×${r.repeats}</text>` : ''}<rect x="8" y="${p.h - 10}" width="${p.w - 16}" height="4" rx="2" fill="#090d1633"/><rect x="8" y="${p.h - 10}" width="${Math.max(share * (p.w - 16), share ? 1.5 : 0)}" height="4" rx="2" fill="#090d16"/></g>`;
  });
  const mk = (id, c) => `<marker id="${id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8z" fill="${c}"/></marker>`;
  const svg = $('graph'); svg.innerHTML = `<defs>${mk('an', '#5c6f98')}${mk('as', '#f59e0b')}${mk('ah', '#ffffff')}</defs>${o}`;
  const whole = Math.min(1.15, view.clientWidth / W, view.clientHeight / H);
  lastFit = tall ? Math.min(1, view.clientWidth / W) : Math.max(.85, whole);
  const z = S.zoom === 'all' ? Math.max(.2, whole) : S.zoom || lastFit; lastZ = z; svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', Math.floor(W * z)); svg.setAttribute('height', Math.floor(H * z));
  svg.style.marginTop = Math.max(0, (view.clientHeight - H * z) / 2) + 'px';
}
function reveal() { const e = document.querySelector('#graph .sel'); if (e) { const v = $('view').getBoundingClientRect(), r = e.getBoundingClientRect(); if (r.left < v.left || r.right > v.right || r.top < v.top || r.bottom > v.bottom) $('view').scrollBy({ left: r.left - v.left - v.width / 2 + r.width / 2, top: r.top - v.top - v.height / 2 + r.height / 2 }); } }

/* ---------- inside a block ---------- */
const KIND = { graph: '#d946ef', conv: '#3b82f6', plain: '#93a4c8', route: '#f59e0b', pool: '#14b8a6', attn: '#f43f5e', detect: '#10b981' };
const big = v => v >= 1e6 ? (v / 1e6).toFixed(2) + 'M' : v >= 1e3 ? (v / 1e3).toFixed(1) + 'k' : String(v);
function wrapText(t, n) { const o = ['']; for (const w of t.split(' ')) (o[o.length - 1] + ' ' + w).trim().length > n ? o.push(w) : o[o.length - 1] = (o[o.length - 1] + ' ' + w).trim(); return o; }
function drawInside() {
  const view = $('view'), svg = $('graph'), key = S.sel + ':', X0 = 18, BW = 330; let T;
  try { T = B.interior(G(), S.sel, ev); } catch (e) { svg.innerHTML = `<text x="20" y="40" style="fill:var(--alertfg)">${esc(e.message)}</text>`; svg.setAttribute('viewBox', '0 0 420 80'); svg.setAttribute('width', 420); svg.setAttribute('height', 80); return; }
  const isOpen = o => o.kids && S.open.has(key + o.id), rows = [], frames = []; let y = 30;
  T.inputs.forEach(i => { rows.push({ o: i, y, h: 28, x: X0, w: BW, input: true }); y += 40; });
  const walk = (L, d) => L.forEach(o => {
    const x = X0 + d * 12, w = BW - d * 24;
    if (isOpen(o)) { const f = { o, y, x, w, d }; frames.push(f); y += 36; walk(o.kids, d + 1); f.h = y - f.y - 4; y += 12; }
    else { const why = wrapText(o.why || '', Math.floor((w - 20) / 6.6)), h = 46 + why.length * 16; rows.push({ o, y, h, x, w, why }); y += h + 16; }
  });
  walk(T.ops, 0);
  const pos = {}, seen = id => { const o = T.byId[id]; return isOpen(o) ? seen(o.kids[o.kids.length - 1].id) : id; }; rows.forEach((r, i) => { pos[r.o.id] = { ...r, i }; });
  let edges = '', maxLane = 0; const busy = [];
  rows.forEach((r, i) => { if (r.input) return; [...new Set((r.o.from || []).map(seen))].forEach(f => {
    const a = pos[f]; if (!a) return;
    if (a.i === i - 1) { edges += `<path class="e" d="M${X0 + BW / 2} ${a.y + a.h}V${r.y - 1}" marker-end="url(#an)"/>`; return; }
    let l = 0; while ((busy[l] || []).some(([p, q]) => a.y < q && r.y > p)) l++; (busy[l] ||= []).push([a.y, r.y]); maxLane = Math.max(maxLane, l + 1);
    const x = X0 + BW + 10 + l * 9, y1 = a.y + a.h - 12, y2 = r.y + 12 + Math.min(l, 2) * 5; edges += `<path class="e skip" d="M${a.x + a.w} ${y1}H${x}V${y2}H${r.x + r.w + 1}" marker-end="url(#as)"/>`;
  }); });
  const W = X0 + BW + 24 + maxLane * 9, H = y + 60, n = node(), sz = o => o[2] === 1 && o[1] > 1600 ? `${o[0]} × ${N(o[1])}` : `${o[0]}×${o[1]}²`, cost = o => [o.p ? big(o.p) + ' params' : '', o.m ? (o.m * 2 / 1e9).toFixed(3) + ' G' : ''].filter(Boolean).join(' · ') || 'free';
  let o = `<text class="sec" x="${X0}" y="18">Inside block ${B.at(G(), n.id)}, ${esc(short(n.module))}</text>`;
  frames.forEach(f => o += `<g class="b" data-op="${f.o.id}" tabindex="0" role="button" aria-expanded="true" aria-label="Close ${esc(f.o.title)}"><rect class="box" x="${f.x}" y="${f.y}" width="${f.w}" height="${f.h}" rx="9" style="fill:var(--grp);stroke:var(--frameline)"/><text class="t" x="${f.x + 10}" y="${f.y + 21}" style="fill:var(--ink)">− ${esc(f.o.title)}</text><text x="${f.x + f.w - 10}" y="${f.y + 21}" text-anchor="end" style="fill:var(--dim)">${cost(f.o)}</text></g>`);
  o += edges;
  rows.forEach(r => {
    if (r.input) { o += `<rect x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="14" style="fill:var(--frame);stroke:var(--frameline)"/><text x="${r.x + 14}" y="${r.y + 19}" style="fill:var(--ink)">${r.o.title}: ${sizeText(r.o.out)}</text>`; return; }
    const q = r.o, c = KIND[q.kind] || '#a78bfa', main = q.title.length > 26 ? q.title.slice(0, 25) + '…' : q.title;
    o += `<g ${q.kids ? `class="b" data-op="${q.id}" tabindex="0" role="button" aria-expanded="false" aria-label="Open ${esc(q.title)}"` : ''}><rect class="box" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="7" fill="${c}"/><text class="t" x="${r.x + 10}" y="${r.y + 19}" fill="#090d16">${q.kids ? '+ ' : ''}${esc(main)}</text><text x="${r.x + r.w - 10}" y="${r.y + 19}" text-anchor="end" fill="#090d16">${sz(q.out)}</text><text x="${r.x + 10}" y="${r.y + 36}" fill="#090d16">${cost(q)}</text>${q.path ? `<text x="${r.x + r.w - 10}" y="${r.y + 36}" text-anchor="end" fill="#090d16" opacity=".75">${esc(q.path)}</text>` : ''}${r.why.map((t, i) => `<text x="${r.x + 10}" y="${r.y + 54 + i * 16}" fill="#090d16" style="font:500 13px Inter,sans-serif">${esc(t)}</text>`).join('')}</g>`;
  });
  const mk = (id, c) => `<marker id="${id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8z" fill="${c}"/></marker>`;
  svg.innerHTML = `<defs>${mk('an', '#8ea2cf')}${mk('as', '#f59e0b')}</defs>${o}`;
  const all = Math.min(1.1, view.clientWidth / W, view.clientHeight / H); lastFit = Math.min(1.1, view.clientWidth / W); const z = lastZ = S.zoom === 'all' ? Math.max(.2, all) : S.zoom || lastFit;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', Math.floor(W * z)); svg.setAttribute('height', Math.floor(H * z)); svg.style.marginTop = '0px';
}
function toggleOp(id) { const k = S.sel + ':' + id; S.open.has(k) ? S.open.delete(k) : S.open.add(k); draw(); document.querySelector(`#graph [data-op="${id}"]`)?.focus({ preventScroll: true }); }
function setView(v) {
  if (v === 'inside' && !node()) return say('Choose a block first', true);
  S.view = v; S.zoom = 0; S.tab = v === 'photo' ? 'image' : v === 'ledger' ? 'ablate' : S.tab === 'image' ? 'block' : S.tab; if (v === 'photo') I.open();
  draw(); panel(); $('view').scrollTo(0, 0); if (v === 'net') reveal();
}

/* ---------- top figures ---------- */
function meter() {
  const f = S.fused, p = f ? ev.fusedParams : ev.params, g = f ? ev.fusedGflops : ev.gflops, bp = f ? evBase.fusedParams : evBase.params, bg = f ? evBase.fusedGflops : evBase.gflops;
  const d = (a, b) => ev.ok && Math.abs(a / b - 1) > 5e-5 ? ` <span class="num">${signed((a / b - 1) * 100, 1)}%</span>` : '';
  $('m-p').innerHTML = `<b>${N(p)}</b> params${ev.ok && !ev.unknown ? d(p, bp) : ' (partial)'}`; $('m-g').innerHTML = `<b>${g.toFixed(2)}</b> GFLOPs${ev.ok && !ev.unknown ? d(g, bg) : ' (partial)'}${helperMeter()}`; helperChip();
  $('m-o').innerHTML = `outputs <span class="num">${ev.strides.map(s => 'P' + Math.log2(s)).join(' ') || 'none'}</span>`;
  $('m-s').innerHTML = ev.ok ? ev.stated ? '<span class="plan">Fits, if your module sizes are right</span>' : '<span class="ok">All blocks fit</span>' : `<span class="bad">${ev.errors} with errors${ev.blocked ? `, ${ev.blocked} waiting` : ''}</span>`;
  $('undo').disabled = !S.hist.past.length; $('redo').disabled = !S.hist.future.length; $('name').textContent = G().name;
  $('scale').innerHTML = Object.keys(G().scales).map(k => `<option${k === G().scale ? ' selected' : ''}>${esc(k)}</option>`).join(''); $('imgsz').value = S.img;
}

/* ---------- panel ---------- */
const sizeText = o => o[1] === 1 && o[2] === 1 ? `${o[0]} numbers` : `${o[0]}×${o[1]}²`;
const label = id => { if (id === B.INPUT) return 'Image'; const i = B.at(G(), id), r = ev.nodes[id]; return `${i} ${short(G().nodes[i].module)}${r.out ? ` (${sizeText(r.out)})` : ''}`; };
const opts = (ids, cur) => ids.map(id => `<option value="${id}"${id === cur ? ' selected' : ''}>${esc(label(id))}</option>`).join('');
const fact = (k, v, tag) => `<dt>${k}</dt><dd>${v}</dd><small>${tag}</small>`;
function trial(fn) { try { const g = fn().graph, e = B.evaluate(g, S.img); const broken = e.errors + (e.blocked || 0); let fix = false; if (broken) try { fix = !!B.repairAll(g); } catch { } return { e, broken, fix }; } catch (x) { return { no: x.message }; } }
function libItem(id, name, about, col, t) {
  const d = t.no ? '' : t.broken ? (t.fix ? '<em style="color:var(--plan)">needs adapter</em>' : `<em class="bad">does not fit</em>`) : `<em>${signed((t.e.params - ev.params) / 1e3, 1)}k · ${signed(t.e.gflops - ev.gflops, 2)} G</em>`;
  return `<button data-lib="${esc(id)}"${t.no ? ' disabled' : ''}><i style="background:${col}"></i><b>${esc(name)}</b>${d}<small>${esc(t.no ? 'Not possible here: ' + t.no : about)}</small></button>`;
}
function blockPanel() {
  const n = node();
  if (!n) {
    const bad = G().nodes.map((n, i) => [n, i]).filter(([n]) => ev.nodes[n.id].errors.length);
    return `<h2>Choose a block</h2><p class="dim">Tap any block in the backbone, neck or heads to see what it costs and change it. The bar inside each block is its share of all GFLOPs. Orange lines are skip connections.</p>${bad.map(([n, i]) => `<div class="alert"><button data-pick="${n.id}">Block ${i}, ${esc(short(n.module))}</button> ${esc(ev.nodes[n.id].errors[0])}</div>`).join('')}<h3>Where the cost goes</h3>${costBars()}`;
  }
  const g = G(), i = B.at(g, n.id), r = ev.nodes[n.id], def = B.M[n.module], det = Bench.isHead(n), f = S.fused, prior = g.nodes.slice(0, i).map(x => x.id), sec = { backbone: 'Backbone', neck: 'Neck', head: 'Detection head' }[B.sectionName(n)];
  let o = `<h2><i style="background:${color(n.module)}"></i>${i} · ${esc(short(n.module))}</h2><p class="dim">${sec}. ${def.about}.</p>`;
  r.errors.forEach(e => o += `<div class="alert">${esc(e)}.</div>`);
  if (r.errors.length) { let f = null; try { f = B.repair(g, n.id); } catch { } if (f) { const e = B.evaluate(f.graph, S.img), k = f.graph.nodes.filter(x => x.note === 'Adapter' && !g.nodes.some(y => y.id === x.id)), extra = k.reduce((s, x) => s + e.nodes[x.id].params, 0); o += `<div class="row"><button class="go" data-act="repair" style="flex:1">Repair it${k.length ? ` with ${k.length} adapter${k.length > 1 ? 's' : ''} (${extra ? '+' + big(extra) + ' params' : 'no parameters'})` : ''}</button></div>`; } }
  if (n.tag === 'adapter') o += '<p class="dim small">An adapter: it only makes shapes fit. Count its cost separately from your module.</p>';
  if (r.unknown) o += '<div class="alert">The cost of this module is not fully known. Add both formulas under Ablate, or read the real numbers from verify.py.</div>';
  if (B.M[n.module].own && r.out) o += '<p class="dim small">This is your own code. Its output size is what you stated. YOLOscope cannot run Python, so verify.py is the real check.</p>';
  if (r.pairs?.pairs > S.led.limits.pairs) o += `<div class="alert">Attention compares ${big(r.pairs.pairs)} pairs of cells here, above your limit of ${big(S.led.limits.pairs)}. Use windows, or move it to a coarser scale.</div>`;
  if (r.blocked) o += `<div class="alert">Waiting: block ${B.at(g, r.waitsFor)} needs fixing first.</div>`;
  if (r.unused) o += '<div class="alert">Nothing reads this block, but it still costs time and memory.</div>';
  const p = f ? r.fusedParams : r.params, gf = f ? r.fusedGflops : r.gflops, tp = f ? ev.fusedParams : ev.params, tg = f ? ev.fusedGflops : ev.gflops;
  o += '<dl class="facts">' + fact('Input', r.inputs.map(s => s ? s[1] === 1 && s[2] === 1 ? sizeText(s) : s.join(' × ') : '?').join('<br>') || '?', 'exact') + (r.out ? det ? (n.module === 'Detect' ? fact('Predictions', N(r.out[1]) + ' boxes', 'exact') : fact('Output', r.out.join(' × '), 'measured')) : (r.maps ? fact('Gives', r.maps.map(s => s.join(' × ')).join('<br>'), 'measured') : fact('Output', r.vector ? sizeText(r.out) : r.out.join(' × '), B.M[n.module].own ? 'stated' : r.measured ? 'measured' : 'exact') + (r.vector ? '' : fact('Stride', r.stride, B.M[n.module].own ? 'stated' : r.measured ? 'measured' : 'exact'))) : '')
    + (r.pairs ? fact('Attention', `${N(r.pairs.cells)} cells together, ${big(r.pairs.pairs)} pairs`, 'exact') : '') + (r.rf ? fact('Receptive field', r.rf === Infinity ? 'whole image' : `${r.rf} px`, r.measured ? 'traced' : 'exact') : '') + (r.rf === Infinity && r.rfLocal > 0 ? fact('Convolutions alone', `${r.rfLocal} px`, 'traced') : '')
    + fact('Parameters', `${N(p)} <span class="dim">${(p / tp * 100 || 0).toFixed(1)}%</span>`, r.maps || r.measured ? 'measured' : 'exact') + fact('GFLOPs', `${gf.toFixed(3)} <span class="dim">${(gf / tg * 100 || 0).toFixed(1)}%</span>`, (r.maps && r.backbone && S.img === r.backbone.input) || (r.measured && r.entry && S.img === r.entry.imgsz) ? 'measured' : 'estimated')
    + (r.attnGflops ? fact('of which attention', r.attnGflops.toFixed(3), 'estimated') : '') + '</dl>';
  o += helperBlockHTML(n);
  if (def.measured) o += measuredHTML(n, r);
  else if (def.hidden && r.out) o += backboneBlockHTML(n, r);
  if (r.rf && !det) o += `<p class="dim small">The receptive field is the theoretical maximum. The area that really matters is usually much smaller.</p>`;
  o += `<div class="row">${S.view === 'inside' ? '<button data-act="openall">Open all layers</button><button data-act="closeall">Close all</button>' : `<button data-act="inside" style="flex:1">See what is inside ${esc(short(n.module))}</button>`}${kernelable(n) ? '<button data-act="kernel" style="flex:1">Watch the kernel</button>' : ''}</div>`;
  o += algoHTML(n);
  if (det && n.module === 'Detect') o += outputs();
  else if (det) o += '';
  else {
    if (r.out) o += explainHTML(n.id);
    if (def.args.some(a => a.type !== 'none' && a.type !== 'one') || (def.kind !== 'multi' && !def.hidden)) o += '<h3>Settings</h3>';
    def.args.forEach((a, k) => {
      if (a.type === 'none' || a.type === 'one') return; const v = k < n.args.length ? n.args[k] : a.def, id = 'arg-' + k; let c;
      if (a.type === 'bool') c = `<input type="checkbox" id="${id}" data-arg="${k}"${v ? ' checked' : ''}>`;
      else if (a.type === 'pattern') c = `<select id="${id}" data-arg="${k}">${B.PATTERNS.map(m => `<option${m === v ? ' selected' : ''}>${m}</option>`).join('')}</select>`;
      else if (a.type === 'mode') c = `<select id="${id}" data-arg="${k}">${['nearest', 'bilinear', 'bicubic'].map(m => `<option${m === v ? ' selected' : ''}>${m}</option>`).join('')}</select>`;
      else c = `<input id="${id}" data-arg="${k}" inputmode="decimal" value="${v === null ? '' : esc(v)}">`;
      const note = a.key === 'c2' && def.kind === 'base' && Number.isInteger(v) && v > 0 ? `Becomes ${B.scaleChannels(g, v)} at scale ${g.scale}` : a.tip || '';
      o += `<div class="f"><label for="${id}">${a.label}<small>${esc(note)}</small></label>${c}</div>`;
    });
    if (def.kind !== 'multi' && !def.hidden) o += `<div class="f"><label for="reps">Repeats<small>${n.repeats > 1 ? `Becomes ${B.scaledRepeats(g, n.repeats)} at scale ${g.scale}` : ''}</small></label><input id="reps" inputmode="numeric" value="${n.repeats}"></div>`;
    o += '<h3>Reads from</h3>';
    n.from.forEach((x, k) => o += `<div class="row"><select id="from-${k}" data-from="${k}" aria-label="Input ${k + 1}">${opts(i ? (x === B.INPUT ? [x, ...prior] : prior) : [B.INPUT], x)}</select>${n.from.length > 1 ? `<button data-unfrom="${k}">Remove</button>` : ''}</div>`);
    if (def.kind === 'multi') o += `<div class="row"><button data-act="addfrom">Add an input</button></div>`;
    const readers = B.consumers(g, n.id), st = B.stageOf(g, n.id, ev);
    o += `<p class="dim small">Read by ${readers.map(x => esc(`${B.at(g, x.id)} ${short(x.module)}`)).join(', ') || 'nothing'}.</p>`;
    const mode = n.module === 'Pick' ? 'insert' : S.mode;
    o += n.module === 'Backbone' ? '' : `<h3>Change the network here</h3>${n.module === 'Pick' ? '' : `<div class="seg"><button data-mode="swap" aria-pressed="${S.mode === 'swap'}">Swap this block</button><button data-mode="insert" aria-pressed="${S.mode === 'insert'}">Insert after it</button></div>`}`;
    const cats = Object.entries(B.M).filter(([k, d]) => k !== 'Detect' && k !== 'Concat' && !d.hidden);
    if (n.module === 'Backbone') o += '';
    else if (mode === 'insert') {
      o += `<div class="f"><label for="feed">New block feeds<small>Other readers keep block ${i}</small></label><select id="feed"><option value="next">the next block</option><option value="all"${S.feed === 'all' ? ' selected' : ''}>all ${readers.length} readers</option></select></div><div class="lib">`;
      o += [['refine', 'Refine stage', 'Conv and a feature block at the same size'], ['down', 'Downsample stage', 'Halves the map and doubles the channels'], ['up', 'Upsample stage', 'Doubles the map and joins the matching backbone block']].map(([k, a, b]) => libItem('stage:' + k, a, b, '#5c6f98', trial(() => B.insertStage(g, n.id, k)))).join('');
      o += cats.map(([k, d]) => libItem(k, short(k), d.about, color(k), trial(() => B.insertAfter(g, n.id, B.defaultSpec(g, k, n.id, ev), S.feed)))).join('') + '</div>';
    } else if (n.module === 'Concat') o += '<p class="dim">Concat has several inputs, so it cannot be swapped for a single-input block. You can insert after it or delete it.</p>';
    else o += '<div class="lib">' + cats.filter(([k]) => k !== n.module).map(([k, d]) => libItem(k, short(k), d.about, color(k), trial(() => B.swapModule(g, n.id, k, ev)))).join('') + '</div>';
    o += `<h3>Move or delete</h3>${st.length > 1 ? `<div class="f"><label for="whole">Whole stage<small>Blocks ${B.at(g, st[0])} to ${B.at(g, st[st.length - 1])}</small></label><input type="checkbox" id="whole"${S.whole ? ' checked' : ''}></div>` : ''}`;
    const ids = S.whole ? st : [n.id];
    o += `<div class="row"><select id="move" aria-label="New position"><option value="">Move to after…</option>${opts([B.INPUT, ...g.nodes.slice(0, -1).map(x => x.id)].filter(x => !ids.includes(x)))}</select><button data-act="move">Move</button></div><div class="row"><button class="danger" data-act="delete">Delete ${ids.length > 1 ? `${ids.length} blocks` : 'block'}</button></div>`;
  }
  o += fusePanel(n);
  return o + `<h3><label for="note">Note</label></h3><input id="note" style="width:100%" maxlength="300" placeholder="Saved with the project and written into the YAML" value="${esc(n.note)}">`;
}
function outputs() {
  const g = G(), d = g.nodes[g.nodes.length - 1], free = g.nodes.slice(0, -1).filter(n => !d.from.includes(n.id)).map(n => n.id), fin = trial(() => B.finerHead(g)); let finer = '';
  if (!fin.no) finer = `Add a P${Math.log2(fin.e.strides[0])} output`;
  return `<h3>Detection outputs</h3>${d.from.map(id => `<div class="f"><span>${ev.nodes[id].stride ? `P${Math.log2(ev.nodes[id].stride)}` : '?'} from ${esc(label(id))}<small>${ev.nodes[id].stride ? `one cell covers ${ev.nodes[id].stride} px` : ''}</small></span><button data-out="${id}"${d.from.length < 2 ? ' disabled' : ''}>Remove</button></div>`).join('')}
  <div class="row"><button data-act="finer"${finer ? '' : ' disabled'}>${finer || 'No finer output possible'}</button></div>${finer && !fin.broken ? `<p class="dim small">Builds the stock P2-style path: ${signed((fin.e.params / ev.params - 1) * 100, 1)}% parameters, ${signed((fin.e.gflops / ev.gflops - 1) * 100, 1)}% GFLOPs.</p>` : ''}
  <div class="row"><select id="addout" aria-label="Block to connect"><option value="">Connect another block…</option>${opts(free)}</select><button data-act="addout">Connect</button></div><p class="dim small">Removing an output also removes neck blocks that only served it.</p>`;
}
function costBars() {
  const t = { backbone: [0, 0], neck: [0, 0], head: [0, 0] }, f = S.fused; G().nodes.forEach(n => { const r = ev.nodes[n.id], a = t[B.sectionName(n)]; a[0] += f ? r.fusedParams : r.params; a[1] += f ? r.fusedGflops : r.gflops; });
  const sum = [0, 1].map(k => Object.values(t).reduce((s, a) => s + a[k], 0) || 1), nm = { backbone: 'Backbone', neck: 'Neck', head: 'Heads' }, col = { backbone: '#3b82f6', neck: '#8b5cf6', head: '#10b981' };
  return ['Parameters', 'GFLOPs'].map((h, k) => `<p class="dim small" style="margin:10px 0 5px">${h}, ${k ? 'estimated' : 'exact'}</p><div class="bars">${Object.keys(t).map(s => `<span>${nm[s]}</span><div><i style="width:${t[s][k] / sum[k] * 100}%;background:${col[s]}"></i></div><span class="num">${(t[s][k] / sum[k] * 100).toFixed(0)}%</span>`).join('')}</div>`).join('');
}
function modelPanel() {
  const g = G();
  return `<h2>Model</h2><div class="f"><label for="mname">Variant name</label><input id="mname" maxlength="80" value="${esc(g.name)}"></div>
  <div class="f"><label for="nc">Classes</label><input id="nc" inputmode="numeric" value="${g.nc}"></div>
  <div class="f"><label for="reg">Box bins (reg_max)<small>${g.regMax > 1 ? 'DFL is active' : '1 = no DFL'}</small></label><input id="reg" inputmode="numeric" value="${g.regMax}"></div>
  <div class="f"><label for="e2e">End-to-end head<small>Adds a second head for training, without NMS at inference</small></label><input type="checkbox" id="e2e"${g.end2end ? ' checked' : ''}></div>
  <div class="f"><label for="fused">Show fused figures<small>Conv and batch norm merged, as at inference</small></label><input type="checkbox" id="fused"${S.fused ? ' checked' : ''}></div>
  <p class="dim small">Percentages at the top compare with ${esc(S.baseName)} at the same scale and classes.</p>${g.nodes[g.nodes.length - 1].module === 'Detect' ? outputs() : `<h3>Head</h3><p class="dim small">${esc(g.nodes[g.nodes.length - 1].module)} reads ${g.nodes[g.nodes.length - 1].from.length} map${g.nodes[g.nodes.length - 1].from.length > 1 ? 's' : ''}. To change which ones, open the head block. After a change, measure it again.</p>`}${trainPanel()}<h3>Where the cost goes</h3>${costBars()}
  ${backboneHTML()}
  ${ultraHTML()}
  <h3>Start again from a baseline</h3><div class="row"><select id="basekey" aria-label="Baseline">${Object.entries(B.BASE).map(([k, b]) => `<option value="${k}">${b.label}</option>`).join('')}</select><button data-act="baseline">Load</button></div><p class="dim small">Replaces the graph and clears the undo history. Save the project first if you want to keep it.</p>`;
}
function filesPanel() {
  const g = G(), f = B.fileName(g);
  return `<h2>Files</h2>${ev.ok ? '' : `<div class="alert">This graph has errors, so Ultralytics would refuse the exported file. ${esc(problem())}</div>`}
  ${reportHTML()}
  ${trainHTML()}
  <h3>Export for Ultralytics</h3><textarea id="yaml" readonly aria-label="Model YAML" spellcheck="false">${esc(B.exportYAML(g))}</textarea>
  <div class="row"><button data-copy="yaml">Copy YAML</button>${B.usesBench(g) ? '' : '<button data-copy="verify">Copy verify.py</button>'}<button data-act="zip"${ev.ok ? '' : ' disabled'}>Save all as .zip</button></div>
  <p class="dim small">${B.usesBench(g) ? 'This network uses modules that Ultralytics does not have, so the YAML alone is not enough. The .zip holds their PyTorch code, the registration, and scripts to verify, train and evaluate.' : `Name the file <span class="num">${esc(f)}</span>. Ultralytics reads the scale from the name. The .zip also holds scripts to verify, train and evaluate.`}</p>
  <h3>Open a model or project</h3><textarea id="paste" style="min-height:110px" placeholder="Paste a model YAML or a saved project" spellcheck="false">${esc(S.importText)}</textarea>
  <div class="row"><button data-act="open">Open pasted text</button><button data-act="pickfile">Choose a file</button><input type="file" id="file" accept=".yaml,.yml,.json,.txt" hidden></div>
  <h3>Project</h3><p class="dim small">Keeps block ids, notes and the comparison baseline. Your work is also saved in this browser as you go.</p><div class="row"><button data-act="saveproject">Save project</button><button data-copy="project">Copy project</button></div>
  <h3>How to cite YOLOscope</h3><p class="small">Assad, S. (2026). <i>YOLOscope</i> (Version 1.2.0) [Computer software]. Zenodo. <a href="https://doi.org/10.5281/zenodo.25767726" target="_blank" rel="noopener">https://doi.org/10.5281/zenodo.25767726</a></p><div class="row"><button data-copy="cite">Copy citation</button></div>
  <h3>Reset YOLOscope</h3><p class="dim small">Clears everything this browser saved for YOLOscope: the network, the ledger, test results and settings, and opens a fresh YOLOv8n. Light or dark and Learn or Research stay as they are. Save the project first if you want to keep your work.</p>${S.askReset ? '<div class="alert">This deletes your saved work in this browser and cannot be undone. Reset now?</div><div class="row"><button data-act="resetyes" class="danger">Yes, reset YOLOscope</button><button data-act="resetno">Cancel</button></div>' : '<div class="row"><button data-act="reset" class="danger">Reset YOLOscope</button></div>'}
  <p class="dim small">Targets Ultralytics ${B.TARGET}. Baseline structures come from its model files (AGPL-3.0).</p>`;
}
function testsPanel() {
  if (!S.tests) S.tests = B.runTests(); const t = S.tests, ok = t.filter(x => x.ok).length; let group = '';
  return `<h2 class="${ok === t.length ? 'ok' : 'bad'}">${ok} of ${t.length} tests pass</h2><p class="dim">Expected figures were measured with Ultralytics ${B.TARGET} at 640 × 640. Parameters must match exactly, GFLOPs within 2%.</p><div class="row"><button data-act="tests">Run again</button></div>${t.map(x => `${x.group !== group ? `<h3>${group = x.group}</h3>` : ''}<div class="test"><b class="${x.ok ? 'ok' : 'bad'}">${x.ok ? 'PASS' : 'FAIL'}</b><div>${esc(x.name)}<br><small>${esc(x.detail)}</small></div></div>`).join('')}`;
}
function panel() {
  document.querySelectorAll('nav button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === S.tab));
  const el = $('panel'), key = S.tab + (S.tab === 'block' ? S.sel : S.tab === 'ablate' ? A.st.tab : ''), y = el.dataset.key === key ? el.scrollTop : 0, foc = document.activeElement?.id;
  try { el.innerHTML = { block: () => learn() ? learnBlockPanel() : blockPanel(), image: () => I.panel(), ablate: () => A.panel(), model: () => learn() ? learnModelPanel() : modelPanel(), files: filesPanel, tests: testsPanel, terms: termsPanel }[S.tab](); } catch (e) { el.innerHTML = `<div class="alert">This panel could not be drawn: ${esc(e.message)}. Undo the last edit to continue.</div>`; }
  el.dataset.key = key; el.scrollTop = y; renderMath(el); if (S.tab === 'block') algoValues(false); if (S.tab === 'image') I.after(); if (foc && el.contains($(foc))) $(foc).focus({ preventScroll: true });
}
function refresh() {
  ev = B.evaluate(G(), S.img);
  let b = S.base; if (b.scales[G().scale]) b = { ...b, scale: G().scale }; gBase = { ...b, nc: G().nc }; ali = null; evBase = B.evaluate(gBase, S.img);
  meter(); draw(); panel(); store(); checkSoon();
}

/* ---------- files ---------- */
function zip(files) {
  const enc = new TextEncoder(), tab = Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xEDB88320 ^ n >>> 1 : n >>> 1; return n >>> 0; }), parts = [], dir = []; let off = 0;
  const rec = (sig, f) => { const a = new DataView(new ArrayBuffer(sig === 0x04034b50 ? 30 : 46)); let p = 0; const u2 = v => { a.setUint16(p, v, true); p += 2; }, u4 = v => { a.setUint32(p, v, true); p += 4; }; u4(sig); if (sig !== 0x04034b50) u2(20); u2(20); u2(0x800); u2(0); u2(0); u2(0x5C21); u4(f.crc); u4(f.d.length); u4(f.d.length); u2(f.n.length); u2(0); if (sig !== 0x04034b50) { u2(0); u2(0); u2(0); u4(0); u4(f.off); } return a.buffer; };
  for (const [name, text] of files) { const d = typeof text === 'string' ? enc.encode(text) : text, n = enc.encode(name); let crc = -1; for (const b of d) crc = tab[(crc ^ b) & 255] ^ crc >>> 8; const f = { n, d, crc: (crc ^ -1) >>> 0, off }; parts.push(rec(0x04034b50, f), n, d); dir.push(rec(0x02014b50, f), n); off += 30 + n.length + d.length; }
  const size = dir.reduce((s, x) => s + (x.byteLength ?? x.length), 0), e = new DataView(new ArrayBuffer(22)); e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, size, true); e.setUint32(16, off, true);
  return new Blob([...parts, ...dir, e.buffer], { type: 'application/zip' });
}
async function save(filename, data) {
  if (downloads) { try { await downloads.save({ filename, data }); say(`Saved ${filename}`); } catch (e) { say(e?.code === 'declined' ? 'Save cancelled' : 'Saving is not available here. Use the Copy buttons.', e?.code !== 'declined'); } return; }
  if (window.claude) return say('Saving is not available in this view. Use the Copy buttons.', true);
  const a = document.createElement('a'); a.href = URL.createObjectURL(data instanceof Blob ? data : new Blob([data])); a.download = filename; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); say(`Saved ${filename}`);
}
function open(text, filename) {
  try {
    if (/^\s*\{/.test(text) && /^\s*\{\s*"schema":\s*"bench-backbone"/.test(text)) return addBackbone(text);
    if (/^\s*\{/.test(text) && /"schema"/.test(text)) { unpack(text); S.importText = ''; S.zoom = 0; refresh(); say('Project opened'); return; }
    const { graph, warnings } = B.importYAML(text, { filename, name: filename ? undefined : 'Imported model' }); S.importText = ''; load(graph, graph, graph.name); say(['Model opened', ...warnings].join('. '), !ev.ok);
  } catch (e) { S.importText = text.length < 200000 ? text : ''; say(`Not opened: ${e.message}`, true); panel(); }
}
async function copy(what) { const t = { yaml: () => B.exportYAML(G()), verify: () => B.verifyScript(G()), project: pack, cite: () => 'Assad, S. (2026). YOLOscope (Version 1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25767726' }[what](); try { await navigator.clipboard.writeText(t); say('Copied'); } catch { if (what === 'yaml') $('yaml').select(); say('Copying was blocked by the browser. Select the text and copy it.', true); } }

/* ---------- events ---------- */
const num = v => { const t = String(v).trim(); return t === '' ? null : Number(t); };
const ACT = {
  tryit: n => { const t = explain(n.id)?.test; if (!t) return; if (!S.led.variants.length) { try { Ledger.add(S.led, { key: 'baseline', name: 'Baseline', hypothesis: 'The reference that everything is compared with.', graph: G() }); } catch (e) { return say(e.message, true); } } apply(t.name, () => ({ graph: t.make() })); Object.assign(A.st, { tab: 'variants', newName: t.name, newHyp: t.hyp, sel: null }); S.tab = 'ablate'; draw(); panel(); $('n-name')?.scrollIntoView({ block: 'center' }); say('The test network is ready. Check the wording, then save it as a variant.'); },
  repair: n => apply(`Repaired block ${B.at(G(), n.id)}`, () => B.repair(G(), n.id)),
  algodeep: () => algoValues(true),
  bbreplace: () => { const b = B.BACKBONES[BB.key]; apply(`Replaced the backbone with ${b.label}`, () => B.replaceBackbone(G(), BB.key, BB.choice, ev)); BB.choice = {}; },
  hbrowse: () => podPick({ pathOnly: true, accept: '.yaml,.yml', done: p => { H.form.data = p; panel(); } }),
  htrain: () => startTraining(), hstop: (n, d) => api(`/api/job/${d.job}/stop`, {}).then(() => say('Stopping the training')).catch(e => say(e.message, true)),
  bbmeasure: () => { H.spec = $('bbspec').value.trim(); if (!H.spec) return say('Write the name of a network, such as resnet34 or timm:regnety_016.', true); measure({ spec: H.spec }, H.spec); },
  bbcode: () => { H.cls = $('bbcls').value.trim(); if (!/^[A-Za-z_]\w*$/.test(H.cls)) return say('Write the name of the class in your file first, such as MyNet.', true); $('bbpy').click(); },
  bbpick: () => $('bbfile').click(), bbprobe: () => save('probe_backbone.py', PY()['probe_backbone.py']),
  report: () => saveReport(),
  inside: () => setView('inside'), closeall: () => { S.open.clear(); draw(); },
  openall: n => { const w = L => L.forEach(o => { if (o.kids) { S.open.add(n.id + ':' + o.id); w(o.kids); } }); w(B.interior(G(), n.id, ev).ops); draw(); },
  delete: n => apply(`Deleted ${S.whole ? 'the stage' : 'block ' + B.at(G(), n.id)}`, () => B.removeNodes(G(), S.whole ? B.stageOf(G(), n.id, ev) : [n.id])),
  move: n => { const to = $('move').value; if (!to) return say('Choose a new position first', true); apply(`Moved ${S.whole ? 'the stage' : short(n.module)}`, () => B.moveNodes(G(), S.whole ? B.stageOf(G(), n.id, ev) : [n.id], to, S.feed)); },
  addfrom: n => apply('Added an input', () => B.patchNode(G(), n.id, { from: [...n.from, n.from[0]] })),
  finer: () => apply('Added a finer output', () => ({ graph: B.finerHead(G()).graph })),
  addout: () => { const v = $('addout').value; if (!v) return say('Choose a block first', true); apply('Connected an output', () => ({ graph: B.addOutput(G(), v, ev).graph })); },
  reset: () => { S.askReset = true; panel(); }, resetno: () => { S.askReset = false; panel(); }, resetyes: () => { try { localStorage.removeItem(KEY); } catch { } S.resetting = true; location.reload(); },
  kernel: n => openKernel(n.id), uload: () => ultraLoad(), remeasure: () => remeasure(),
  baseline: () => { const k = $('basekey').value, g = B.baseline(k, 'n', G().nc); load(g, g, g.name); say(`Loaded ${g.name}`); },
  zip: () => save(B.fileName(G()).replace('.yaml', '.zip'), zip([...Ledger.pack([{ id: 'v0', key: 'manual', name: G().name, file: B.fileName(G()).replace('.yaml', ''), factor: '', hypothesis: '', graph: G() }], S.led.settings, PY()), ['project.json', pack()]])),
  saveproject: () => save(B.slug(G().name) + '.json', pack()), open: () => open($('paste').value), pickfile: () => $('file').click(), tests: () => { S.tests = B.runTests(); panel(); say('Tests finished'); }
};
$('panel').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; const d = b.dataset, n = node(); if (d.term) return openTerm(d.term); if (S.tab === 'image') return I.click(d); if (S.tab === 'ablate') return A.click(d);
  if (d.pick) { S.sel = d.pick; draw(); panel(); reveal(); }
  else if (d.mode) { S.mode = d.mode; panel(); }
  else if (d.copy) copy(d.copy);
  else if (d.out) apply('Removed an output', () => B.removeOutput(G(), d.out));
  else if (d.unfrom) apply('Removed an input', () => B.patchNode(G(), n.id, { from: n.from.filter((_, k) => k !== +d.unfrom) }));
  else if (d.lib) {
    if (d.lib.startsWith('stage:')) apply(`Inserted a stage after block ${B.at(G(), n.id)}`, () => B.insertStage(G(), n.id, d.lib.slice(6)));
    else if (S.mode === 'insert' || n.module === 'Pick') apply(`Inserted ${short(d.lib)} after block ${B.at(G(), n.id)}`, () => B.insertAfter(G(), n.id, B.defaultSpec(G(), d.lib, n.id, ev), S.feed));
    else apply(`Swapped ${short(n.module)} for ${short(d.lib)}`, () => B.swapModule(G(), n.id, d.lib, ev));
  } else if (ACT[d.act]) ACT[d.act](n, d);
});
$('panel').addEventListener('change', e => {
  const t = e.target, n = node(), d = t.dataset; if (S.tab === 'image') return I.change(t); if (S.tab === 'ablate') return A.change(t);
  if (d.arg !== undefined) { const v = t.type === 'checkbox' ? t.checked : t.tagName === 'SELECT' ? t.value : num(t.value), a = B.M[n.module].args[+d.arg]; if (Number.isNaN(v) || (v === null && a.type !== 'intnull')) { say(`Not changed: ${a.label} needs a number.`, true); return panel(); } apply(`Changed ${a.label.toLowerCase()} of block ${B.at(G(), n.id)}`, () => B.patchNode(G(), n.id, { arg: [+d.arg, v] })); }
  else if (d.from !== undefined) apply(`Rewired block ${B.at(G(), n.id)}`, () => B.patchNode(G(), n.id, { from: n.from.map((f, k) => k === +d.from ? t.value : f) }));
  else if (t.id === 'fu-a' || t.id === 'fu-b') { FU[t.id.slice(3)] = +t.value; if (FU.b <= FU.a) FU.b = FU.a + 1; panel(); }
  else if (t.id === 'ufile') { U.file = t.value; U.err = ''; panel(); }
  else if (t.id === 'uscale') { U.scale = t.value; }
  else if (t.id === 'act') apply(`Activation ${t.value}`, () => B.patchModel(G(), { activation: t.value }));
  else if (t.id.startsWith('gain-')) { const v = num(t.value); if (v >= 0 && v <= 100 && t.value.trim()) { S.led.settings[t.id.slice(5)] = v; store(); say('Saved for all variants'); } else say('A loss weight must be a number from 0 to 100.', true); panel(); }
  else if (t.id === 'reps') apply('Changed repeats', () => B.patchNode(G(), n.id, { repeats: num(t.value) }));
  else if (t.id === 'note') apply('Changed a note', () => B.patchNode(G(), n.id, { note: t.value }));
  else if (t.id === 'feed') { S.feed = t.value; panel(); } else if (t.id === 'whole') { S.whole = t.checked; panel(); }
  else if (t.id === 'mname') apply('Renamed the variant', () => B.patchModel(G(), { name: t.value.trim() }));
  else if (t.id === 'nc') apply('Changed the class count', () => B.patchModel(G(), { nc: num(t.value) }));
  else if (t.id === 'reg') apply('Changed the box bins', () => B.patchModel(G(), { regMax: num(t.value) }));
  else if (t.id === 'e2e') apply('Changed the head type', () => B.patchModel(G(), { end2end: t.checked }));
  else if (t.id === 'fused') { S.fused = t.checked; meter(); panel(); }
  else if (t.id === 'bbkey') { BB.key = t.value; BB.choice = {}; panel(); }
  else if (d.bbtap) { BB.choice[d.bbtap] = +t.value; panel(); }
  else if (t.id === 'bbpy' && t.files[0]) { const f = t.files[0], stem = f.name.replace(/\.py$/i, '').replace(/\W/g, '_').replace(/^(\d)/, '_$1'); f.text().then(code => measure({ code, module: stem, cls: H.cls }, `${H.cls} from ${f.name}`)); }
  else if (['hw', 'htest'].includes(t.id)) { H.form[{ hw: 'which', htest: 'test' }[t.id]] = t.value; panel(); }
  else if (t.id === 'himg') H.form.imagenet = t.checked;
  else if (t.id === 'bbfile' && t.files[0]) { const f = t.files[0]; if (f.size > 2e6) return say('Not added: the file is too large for a backbone.json.', true); f.text().then(addBackbone); }
  else if (t.id === 'paste') S.importText = t.value;
  else if (t.id === 'file' && t.files[0]) { const f = t.files[0]; if (f.size > 2e6) return say('Not opened: the file is too large for a model file.', true); f.text().then(x => open(x, f.name)); }
});
const pickBlock = e => { const g = e.target.closest('g.b'); if (S.view === 'inside') { if (g) toggleOp(g.dataset.op); return; } S.sel = g ? g.dataset.id : null; S.whole = false; S.tab = 'block'; draw(); panel(); store(); };
$('graph').addEventListener('click', pickBlock);
$('graph').addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); const id = e.target.closest('g.b')?.dataset.id; pickBlock(e); if (S.view === 'net') document.querySelector(`#graph [data-id="${id}"]`)?.focus(); }
  if (S.view === 'inside') return;
  const st = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
  if (st) { e.preventDefault(); const g = G(), i = Math.min(g.nodes.length - 1, Math.max(0, (S.sel ? B.at(g, S.sel) : -1) + st)); S.sel = g.nodes[i].id; S.tab = 'block'; draw(); panel(); reveal(); document.querySelector('#graph .sel').focus({ preventScroll: true }); }
  if (e.key === 'Delete' && !learn() && node() && !Bench.isHead(node())) { S.whole = false; ACT.delete(node()); }
});
$('panel').addEventListener('toggle', e => { if (e.target.id === 'bbany') BB.open = e.target.open; if (e.target.id === 'algo' && e.target.open !== S.algo) { S.algo = e.target.open; if (S.algo) algoValues(false); } if (e.target.id === 'fusebox' && e.target.open !== FU.open) { FU.open = e.target.open; if (FU.open) panel(); } }, true);
document.querySelector('nav').addEventListener('click', e => { const t = e.target.dataset.tab; if (!t) return; S.tab = t; const want = t === 'image' ? 'photo' : t === 'ablate' ? (S.view === 'photo' ? 'net' : S.view) : ['photo', 'ledger'].includes(S.view) ? 'net' : S.view; if (want !== S.view) { setView(want); if (S.tab !== t) { S.tab = t; panel(); } return; } panel(); });
$('views').addEventListener('click', e => { if (e.target.dataset.view) setView(e.target.dataset.view); });
$('zoom').addEventListener('click', e => { const z = e.target.dataset.z; if (z === undefined) return; if (S.view === '3d') return z === '0' ? D3.fit() : D3.zoom(z === '1' ? .8 : 1.25); S.zoom = z === '0' ? (S.zoom === 'all' ? 0 : 'all') : Math.min(2.5, Math.max(.2, lastZ * (z === '1' ? 1.25 : .8))); draw(); });
$('mode-learn').onclick = () => setUIMode('learn'); $('mode-research').onclick = () => setUIMode('research'); $('theme').onclick = () => setTheme(themeNow() === 'light' ? 'dark' : 'light');
matchMedia('(prefers-color-scheme: light)').addEventListener?.('change', () => { if (!UIP.theme) { applyUI(); D3.theme?.(); draw(); } });
$('undo').onclick = () => step('undo'); $('redo').onclick = () => step('redo');
$('scale').onchange = e => apply(`Scale ${e.target.value}`, () => B.patchModel(G(), { scale: e.target.value }));
$('imgsz').onchange = e => { S.img = +e.target.value; refresh(); say(`Image size ${S.img}`); };
addEventListener('keydown', e => { if (learn() || !(e.ctrlKey || e.metaKey) || /INPUT|TEXTAREA/.test(e.target.tagName)) return; const k = e.key.toLowerCase(); if (k === 'z' || k === 'y') { e.preventDefault(); step(k === 'y' || e.shiftKey ? 'redo' : 'undo'); } });
let size = ''; const watch = new ResizeObserver(() => { const s = $('view').clientWidth + 'x' + $('view').clientHeight; if (s !== size && ev) { size = s; draw(); } }); watch.observe($('view'));

/* ---------- a downloaded copy, opened by double-click ---------- */
/* Browsers do not let a file:// page fetch or import the files beside it. A plain script tag is allowed, so offline.js and
   practice-model.js carry the same files as text. */
const LOCAL = !/^https?:$/.test(location.protocol), localURL = t => URL.createObjectURL(new Blob([t], { type: 'text/javascript' }));
const localScript = (file, key) => window[key] ? Promise.resolve(window[key]) : new Promise((ok, no) => { const s = document.createElement('script'); s.src = file; s.onload = () => ok(window[key]); s.onerror = () => { s.remove(); no(Object.assign(new Error(`The file ${file} is missing. Unpack the whole zip, then open index.html from that folder.`), { incomplete: true })); }; document.head.append(s); });
const localFiles = () => localScript('offline.js', 'BENCH_FILES');
const bytes = t => { const b = atob(t), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; };
/* A file:// page may start only a classic worker, so the runtime comes as a plain script and the import line goes. */
async function localWorker() { const f = await localFiles(), code = f.infer.replace(/^import .*$/m, '').replaceAll('import.meta.url', 'location.href'), w = new Worker(localURL(`${f.ort}\n${code}`)), wasm = bytes(f.wasm).buffer; w.postMessage({ type: 'local', glue: f.glue.replaceAll('import.meta.url', '"https://local.invalid/"'), wasm }, [wasm]); return w; }
async function practiceText() { if (LOCAL) return localScript('practice-model.js', 'BENCH_PRACTICE'); const r = await fetch('practice-model.js'); if (!r.ok) throw new Error(); return (await r.text()).split('"')[1]; }
/*IMAGE*/
/*VIEW3D*/
/*INSPECT*/
/*ADVISE*/
/*ABLATE*/
function start(saved) {
  applyUI(); if (learn() && !['block', 'image', 'terms', 'model'].includes(S.tab)) S.tab = 'block';
  let text = typeof saved?.project === 'string' ? saved.project : null; if (!text) try { text = localStorage.getItem(KEY); } catch { }
  if (text) try { unpack(text); } catch { say('The saved work could not be read, so YOLOscope opened a fresh YOLOv8n.', true); }
  if (!text) S.sel = G().nodes[4].id; if (S.led.variants.length) A.st.sel = Ledger.proposedOf(S.led)?.id ?? null;
  refresh();
}
window.claude?.hot?.snapshot?.(() => ({ project: pack() }));
$('panel').addEventListener('input', e => { const t = e.target; if (t.id === 'hdata') H.form.data = t.value; else if (t.id === 'hseeds') H.form.seeds = t.value; else if (t.id === 'bbspec') H.spec = t.value; else if (t.id === 'bbcls') H.cls = t.value; });
helperStart();
window.claude?.hot?.ready ? window.claude.hot.ready(start) : start(window.claude?.hot?.data);
if (window.claude?.use) window.claude.use('downloads').then(d => { downloads = d; }).catch(() => { });
}
