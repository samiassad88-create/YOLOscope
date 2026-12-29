/* ---------- 3D dissection view ----------
   Shows the same graph object as the 2D view. Everything is drawn in a few batches: slabs, outlines, links, pulses,
   faces, labels, floor. It renders only when something changes or plays. */
const D3 = (() => {
  const st = { explode: 0, open: new Set(), faces: 'plain', t: null, play: false, big: false }, eye = { th: -.42, ph: 1.08, r: 40, x: 0, y: 1, z: 0 }, calm = matchMedia('(prefers-reduced-motion:reduce)');
  let T = null, R = null, scene, cam, el, box = null, loading = null, broken = '', data = null, ghost = {}, now = {}, raf = 0, free = false, key = '', fitted = '', last = 0, fps = 0, drawn = 0, wholeNext = false, sizeKey = '';
  const lg = Math.log2, side = n => Math.max(.4, .55 * (lg(Math.max(n, 2)) - 2.05)), thick = c => Math.max(.12, .15 * (lg(Math.max(c, 1)) - 2.2)), ZGAP = 4.4; let FLOOR = '#090d16'; const floorNow = () => document.documentElement.dataset.theme === 'light' ? '#eef1f7' : '#090d16';

  /* --- scene data: plain numbers, no 3D library, so it can be compared with the 2D graph --- */
  function flatten(ops, out = [], end = {}) { for (const o of ops) if (o.kids && o.kind === 'group') { flatten(o.kids, out, end); end[o.id] = end[o.kids[o.kids.length - 1].id] || o.kids[o.kids.length - 1].id; } else { out.push(o); end[o.id] = o.id; } return { out, end }; }
  function build(amount) {
    const g = G(), L = layout(), strides = L.strides, zOf = r => (r - (strides.length - 1) / 2) * ZGAP, slabs = [], links = [], frames = [], cols = [], info = {};
    for (const n of g.nodes) {
      const p = L.pos[n.id], r = ev.nodes[n.id], f = amount(n.id), det = Bench.isHead(n), shape = det ? null : r.out || [32, 40, 40]; let ops = null, end = null, len = 0;
      if (f > .02 && r.out) { const I3 = B.interior(g, n.id, ev), F = flatten(I3.ops); ops = F.out; end = F.end; if (det) { const lane = {}; ops.forEach(o => { const m = /^(one2one_)?cv([23])\.(\d+)/.exec(o.path || ''); lane[o.id] = m ? { lv: +m[3], cls: m[2] === '3', copy: !!m[1] } : null; }); const count = {}; ops.forEach(o => { const q = lane[o.id], k = q ? q.lv + (q.cls ? 'c' : 'b') + (q.copy ? 'x' : '') : 'end'; o.lane = q; o.step = count[k] = (count[k] ?? -1) + 1; }); const mx = Math.max(...ops.filter(o => o.lane).map(o => o.step)) + 1; ops.forEach(o => { if (!o.lane) o.step += mx; }); len = (mx + 2) * .95; } else len = ops.reduce((s, o) => s + thick(o.out[0]) + .5, -.5); }
      const w0 = det ? .5 : thick(shape[0]); info[n.id] = { n, p, r, f, det, shape, ops, end, len, w0, w: w0 + (Math.max(len, w0) - w0) * f }; cols[p.col] = Math.max(cols[p.col] || 0, info[n.id].w);
    }
    const X = []; let x = 0; for (let c = 0; c < cols.length; c++) { X[c] = x + (cols[c] || .3) / 2; x += (cols[c] || .3) + 1.25; }
    const neckX = X[L.split] !== undefined ? X[L.split] - (cols[L.split] || .3) / 2 - .62 : null;
    for (const n of g.nodes) {
      const q = info[n.id], cx = X[q.p.col], base = B.CATS[B.M[n.module].cat][1], bad = q.r.errors.length, i = B.at(g, n.id), name = `${i} ${short(n.module)}`; q.first = {}; q.last = {};
      const put = (k, o) => { const s = { key: k, node: n.id, ...o }; slabs.push(s); return s; };
      if (!q.ops) {
        if (q.det) n.from.forEach((f, k) => { const src = info[f], h = side(src?.shape?.[1] || 20), s = put(`${n.id}|${k}`, { x: cx, z: zOf(src?.p.row ?? 0), y: 0, sx: .5, sy: h * .8, sz: h * .8, color: bad ? '#ff5c70' : base, name: k ? '' : name, sub: q.r.strides ? 'P' + lg(q.r.strides[k]) + ' output' : '' }); q.first[f] = q.last[f] = s.key; });
        else { const h = side(q.shape[1]), s = put(n.id, { x: cx, z: zOf(q.p.row), y: 0, sx: q.w0, sy: h, sz: side(q.shape[2]), color: bad ? '#ff5c70' : base, dim: q.r.blocked, name, sub: q.r.out ? sizeText(q.shape) : bad ? 'error' : 'waiting', face: true, shape: q.shape }); q.first.any = q.last.any = s.key; }
        continue;
      }
      let at = cx - q.w / 2, top = 0, wide = 0; const mine = {};
      for (const o of q.ops) {
        const [c, h, w] = o.out, flat = h === 1 || w === 1 || (q.det && !o.lane), sx = flat ? .22 : thick(c), k = `${n.id}/${o.id}`; let sy = flat ? .7 : side(h), sz = flat ? .7 : side(w), y = 0, z = zOf(q.p.row), ox;
        if (q.det) { ox = cx + ((o.step + .5) * .95 - q.len / 2) * q.f; if (o.lane) { z = zOf(info[n.from[o.lane.lv]]?.p.row ?? 0); sy *= .62; sz *= .62; y = ((o.lane.cls ? 1 : 0) + (o.lane.copy ? 2 : 0)) * (sy + .75) * q.f; } else { z = 0; sy = sz = 1.5; } } else { ox = cx + (at + sx / 2 - cx) * 1; at += (sx + .5) * q.f + (1 - q.f) * 0; if (q.f < 1) ox = cx + (ox - cx); }
        const s = put(k, { op: o.id, x: ox, y, z, sx, sy, sz, color: KIND[o.kind] || '#a78bfa', name: '', sub: q.f > .6 ? o.title.replace(/, stride 2/, ' s2').replace(/Split: (\w+) half/, 'Split $1').replace(/Depthwise conv/, 'DWConv').slice(0, 17) : '', why: o.why, title: o.title, out: o.out }); mine[o.id] = s; top = Math.max(top, y + sy); wide = Math.max(wide, sz);
      }
      const L0 = q.ops[0], Ln = q.ops[q.ops.length - 1];
      if (q.det) n.from.forEach((f, k) => { const s = q.ops.find(o => o.lane && o.lane.lv === k && !o.lane.cls && !o.lane.copy); q.first[f] = s && mine[s.id].key; }); else { q.first.any = mine[L0.id].key; q.last.any = mine[Ln.id].key; }
      const prev = {}; q.ops.forEach((o, j) => { [...new Set(o.from.map(f => q.end[f] || f))].forEach(f => { if (mine[f]) links.push({ a: mine[f].key, b: mine[o.id].key, inner: true, skip: !q.det && q.ops[j - 1]?.id !== f, node: n.id }); else if (q.det && o.lane?.cls && !o.lane.copy) links.push({ a: null, src: n.from[o.lane.lv], b: mine[o.id].key, inner: true, node: n.id }); }); });
      if (!q.det) frames.push({ node: n.id, x: cx, z: zOf(q.p.row), sx: q.w + .5, sy: top + .35, sz: wide + .5, color: base, name, sub: q.r.out ? sizeText(q.shape) : '' }); else slabs.push({ key: n.id + '|name', node: n.id, ghost: true, x: cx, y: top + .4, z: zOf(0), sx: 0, sy: 0, sz: 0, name, sub: '' });
    }
    for (const n of g.nodes) n.from.forEach(f => { const a = info[f], b = info[n.id]; if (!a) return; const to = b.first[b.det ? f : 'any']; if (to) links.push({ a: a.last.any, b: to, from: f, to: n.id, skip: b.p.col - a.p.col > 1 && !(b.det && true) }); });
    const byKey = Object.fromEntries(slabs.map(s => [s.key, s])); links.forEach(l => { if (!l.a && l.src) l.a = info[l.src].last.any; });
    const steps = []; g.nodes.forEach(n => { const q = info[n.id]; if (q.ops && q.f > .5) q.ops.forEach(o => steps.push({ node: n.id, keys: [`${n.id}/${o.id}`] })); else steps.push({ node: n.id, keys: slabs.filter(s => s.node === n.id && !s.ghost).map(s => s.key) }); });
    return { slabs, links: links.filter(l => byKey[l.a] && byKey[l.b]), frames, byKey, steps, strides, zOf, neckX, width: x - 1.25, depth: strides.length * ZGAP, lastX: X[X.length - 1] };
  }

  /* --- library and stage --- */
  function boot() {
    if (T || broken) return Promise.resolve(); if (loading) return loading;
    return loading = (LOCAL ? localFiles().then(f => import(localURL(f.three))) : import('./three.js')).then(m => { window.THREE = m; }, e => { broken = e?.incomplete ? e.message.replace(/^(.)/, x => x.toLowerCase()).replace(/\.$/, '') : 'the 3D library could not be loaded'; }).then(() => { if (!broken) try { setup(); } catch (e) { broken = 'this browser cannot draw 3D (' + String(e.message || e).slice(0, 80) + ')'; } });
  }
  const mesh = {}, atlas = { cells: {}, n: 0 };
  function setup() {
    const test = document.createElement('canvas'); if (!(test.getContext('webgl2') || test.getContext('webgl'))) throw new Error('WebGL is off');
    T = window.THREE; el = $('gl'); R = new T.WebGLRenderer({ canvas: el, antialias: true, powerPreference: 'high-performance' }); FLOOR = floorNow(); R.setClearColor(FLOOR); R.setPixelRatio(Math.min(2, devicePixelRatio || 1)); R.info.autoReset = true;
    scene = new T.Scene(); scene.fog = new T.Fog(FLOOR, 30, 120); cam = new T.PerspectiveCamera(38, 1, .5, 900);
    scene.add(new T.HemisphereLight(0xdfe8ff, 0x28324c, 2.1)); const sun = new T.DirectionalLight(0xffffff, 1.7); sun.position.set(-6, 14, 9); scene.add(sun);
    const inst = (geo, mat, n) => { const m = new T.InstancedMesh(geo, mat, n); m.count = 0; m.frustumCulled = false; scene.add(m); return m; };
    mesh.slabs = inst(new T.BoxGeometry(1, 1, 1), new T.MeshLambertMaterial(), 1400); mesh.pulses = inst(new T.SphereGeometry(.15, 10, 8), new T.MeshBasicMaterial({ color: 0xffffff }), 400);
    const lines = (o = {}) => { const m = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ vertexColors: true, transparent: true, ...o })); m.frustumCulled = false; scene.add(m); return m; }; mesh.edges = lines({ opacity: .55 }); mesh.mark = lines({ depthTest: false });
    mesh.links = new T.Mesh(new T.BufferGeometry(), new T.MeshBasicMaterial({ vertexColors: true })); mesh.links.frustumCulled = false; scene.add(mesh.links);
    const c = atlas.canvas = document.createElement('canvas'); c.width = c.height = 2048; atlas.tex = new T.CanvasTexture(c); atlas.tex.anisotropy = 4;
    const quad = (tex, bill) => { const g = new T.InstancedBufferGeometry(), p = new T.PlaneGeometry(1, 1); g.index = p.index; g.setAttribute('position', p.attributes.position); g.setAttribute('uv', p.attributes.uv); const m = new T.Mesh(g, new T.ShaderMaterial({ transparent: true, depthWrite: !bill, uniforms: { map: { value: tex }, fogC: { value: new T.Color(FLOOR).convertLinearToSRGB() }, near: { value: 30 }, far: { value: 120 }, least: { value: 0 } },
      vertexShader: `attribute vec3 at;attribute vec4 cell;attribute vec3 dim;uniform float near,far,least;varying vec2 v;varying float f;varying float b;void main(){v=cell.xy+uv*cell.zw;b=dim.z;vec4 p;${bill ? 'p=modelViewMatrix*vec4(at,1.);float k=clamp(-p.z*least/dim.y,1.,2.6);p.xy+=vec2(position.x,position.y+.5)*dim.xy*k;' : 'p=modelViewMatrix*vec4(at.x,at.y+position.y*dim.y,at.z+position.x*dim.x,1.);'}f=smoothstep(near,far,-p.z);gl_Position=projectionMatrix*p;${bill ? 'vec4 q=projectionMatrix*(p+vec4(0.,0.,2.2,0.));gl_Position.z=q.z/q.w*gl_Position.w;' : ''}}`,
      fragmentShader: `uniform sampler2D map;uniform vec3 fogC;varying vec2 v;varying float f;varying float b;void main(){vec4 c=texture2D(map,v);if(c.a<.06)discard;gl_FragColor=vec4(mix(c.rgb*b,fogC,f),c.a${bill ? '*(1.-f*.8)' : ''});}` , side: T.DoubleSide })); m.frustumCulled = false; scene.add(m); return m; };
    mesh.labels = quad(atlas.tex, true); mesh.labels.renderOrder = 3; ghost.canvas = document.createElement('canvas'); ghost.canvas.width = ghost.canvas.height = 2048; ghost.tex = new T.CanvasTexture(ghost.canvas); ghost.tex.magFilter = T.NearestFilter; ghost.tex.minFilter = T.LinearFilter; ghost.tex.generateMipmaps = false; mesh.faces = quad(ghost.tex, false);
    mesh.grid = null; el.addEventListener('webglcontextlost', e => { e.preventDefault(); broken = 'the graphics driver stopped the 3D view'; stop(); if (S.view === '3d') { setView('net'); say('The 3D view stopped, so YOLOscope went back to 2D.', true); } }); controls();
  }
  function labelCell(name, sub) {
    const id = name + '\n' + sub; if (atlas.cells[id]) return atlas.cells[id]; if (atlas.n >= 256) { atlas.cells = {}; atlas.n = 0; atlas.canvas.getContext('2d').clearRect(0, 0, 2048, 2048); } const i = atlas.n++, cx = (i % 8) * 256, cy = Math.floor(i / 8) * 64, x = atlas.canvas.getContext('2d'); x.clearRect(cx, cy, 256, 64); x.textAlign = 'center'; x.lineJoin = 'round'; x.strokeStyle = '#090d16'; x.lineWidth = 7;
    const t = (s, y, f, c) => { x.font = f; x.strokeText(s, cx + 128, y, 250); x.fillStyle = c; x.fillText(s, cx + 128, y, 250); }; if (name) t(name, cy + 27, '700 27px "JetBrains Mono",monospace', '#ffffff'); if (sub) t(sub, cy + (name ? 55 : 40), '500 23px "JetBrains Mono",monospace', '#c5d1ea'); atlas.tex.needsUpdate = true; return atlas.cells[id] = [cx / 2048, 1 - (cy + 64) / 2048, .125, 64 / 2048];
  }

  /* --- filling the batches --- */
  const attr = (m, name, arr, n) => { const g = m.geometry, a = g.getAttribute(name); if (a && a.array.length >= arr.length) { a.array.set(arr); a.needsUpdate = true; } else { const big = new Float32Array(Math.max(900 * n, arr.length * 2)); big.set(arr); g.setAttribute(name, new T.InstancedBufferAttribute(big, n)); g._maxInstanceCount = undefined; } };
  const lineSet = (m, pos, col) => { m.geometry.dispose(); m.geometry = new T.BufferGeometry(); m.geometry.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); m.geometry.setAttribute('color', new T.Float32BufferAttribute(col, 3)); m.visible = pos.length > 0; };
  const cube = (pos, col, x, y, z, a, b, c, rgb) => { const X = [x - a / 2, x + a / 2], Y = [y, y + b], Z = [z - c / 2, z + c / 2], e = (p, q) => { pos.push(...p, ...q); col.push(...rgb, ...rgb); }; for (const u of Y) for (const w of Z) e([X[0], u, w], [X[1], u, w]); for (const u of X) for (const w of Z) e([u, Y[0], w], [u, Y[1], w]); for (const u of X) for (const w of Y) e([u, w, Z[0]], [u, w, Z[1]]); };
  function curve(l) {
    const a = data.byKey[l.a], b = data.byKey[l.b], p0 = [a.x + a.sx / 2, a.y + a.sy * .5, a.z], p3 = [b.x - b.sx / 2, b.y + b.sy * .5, b.z], dx = p3[0] - p0[0]; let p1, p2;
    if (l.skip) { const up = Math.max(a.sy, b.sy) * (l.inner ? .5 : .62) + Math.min(l.inner ? 1.6 : 5, Math.abs(dx) * (l.inner ? .3 : .22)); p0[0] = a.x; p0[1] = a.y + a.sy; p3[0] = b.x; p3[1] = b.y + b.sy; p1 = [a.x + dx * .12, p0[1] + up, a.z]; p2 = [b.x - dx * .12, p3[1] + up, b.z]; } else { const k = Math.max(.35, Math.abs(dx) * .45); p1 = [p0[0] + k, p0[1], p0[2]]; p2 = [p3[0] - k, p3[1], p3[2]]; }
    return u => { const v = 1 - u, A = v * v * v, B1 = 3 * v * v * u, C = 3 * v * u * u, D = u * u * u; return [0, 1, 2].map(i => A * p0[i] + B1 * p1[i] + C * p2[i] + D * p3[i]); };
  }
  function tubes() {
    const pos = [], col = [], idx = [], c = new T.Color(), sel = S.sel; data.links.forEach(l => {
      const f = curve(l), n = l.skip ? 22 : l.inner ? 5 : 12, hot = !l.inner && (l.from === sel || l.to === sel), r = l.inner ? .025 : hot ? .06 : .042; c.set(hot ? '#ffffff' : l.skip ? '#f59e0b' : l.inner ? '#7f93c4' : '#6d82b5'); l.at = f; const start = pos.length / 3; let q = f(0);
      for (let i = 0; i <= n; i++) { const p = f(i / n), nx = f(Math.min(1, (i + 1) / n)), pv = i ? q : p, d = [nx[0] - pv[0], nx[1] - pv[1], nx[2] - pv[2]], h = Math.hypot(...d) || 1; d.forEach((v, k) => { d[k] = v / h; }); let s = [d[2], 0, -d[0]]; const m = Math.hypot(...s); s = m > .01 ? s.map(v => v / m) : [1, 0, 0]; const u = [d[1] * s[2] - d[2] * s[1], d[2] * s[0] - d[0] * s[2], d[0] * s[1] - d[1] * s[0]]; for (const [e, g2] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) { pos.push(p[0] + r * (e * s[0] + g2 * u[0]), p[1] + r * (e * s[1] + g2 * u[1]), p[2] + r * (e * s[2] + g2 * u[2])); col.push(c.r, c.g, c.b); } if (i) for (let k = 0; k < 4; k++) { const a = start + (i - 1) * 4 + k, b = start + (i - 1) * 4 + (k + 1) % 4; idx.push(a, b, a + 4, b, b + 4, a + 4); } q = p; }
    }); const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new T.Float32BufferAttribute(col, 3)); g.setIndex(idx); mesh.links.geometry.dispose(); mesh.links.geometry = g;
  }
  function rebuild() {
    data = build(id => now[id] || 0); const M4 = new T.Matrix4(), q0 = new T.Quaternion(), v = new T.Vector3(), w = new T.Vector3(), solid = data.slabs.filter(s => !s.ghost).slice(0, 1400); data.solid = solid;
    solid.forEach((s, i) => { s.i = i; M4.compose(v.set(s.x, s.y + s.sy / 2, s.z), q0, w.set(s.sx, s.sy, s.sz)); mesh.slabs.setMatrixAt(i, M4); }); mesh.slabs.count = solid.length; mesh.slabs.instanceMatrix.needsUpdate = true; mesh.slabs.computeBoundingSphere();
    const pos = [], col = [], c = new T.Color(); solid.forEach(s => { c.set(s.color).multiplyScalar(1.5); cube(pos, col, s.x, s.y, s.z, s.sx, s.sy, s.sz, [c.r, c.g, c.b]); }); data.frames.forEach(f => { c.set(f.color); cube(pos, col, f.x, 0, f.z, f.sx, f.sy, f.sz, [c.r, c.g, c.b]); }); lineSet(mesh.edges, pos, col); tubes(); labels(); marks(); faces(); paint();
    if (mesh.grid) { scene.remove(mesh.grid); mesh.grid.geometry.dispose(); } const size = Math.ceil(Math.max(data.width + 14, data.depth + 14) / 2) * 2; const lt = floorNow() !== '#090d16'; mesh.grid = new T.GridHelper(size, size / 2, lt ? 0xb7c2d8 : 0x2c3b63, lt ? 0xd5dce9 : 0x182238); mesh.grid.position.set(data.width / 2, -.02, 0); scene.add(mesh.grid);
  }
  function labels() {
    const at = [], cell = [], dim = [], add = (x, y, z, name, sub, k = 1) => { at.push(x, y, z); cell.push(...labelCell(name, sub)); dim.push(2.9 * k, .73 * k, 1); };
    data.slabs.forEach(s => { if (s.name || s.sub) { const inner = !!s.op, stag = inner ? (data.solid.filter(z => z.node === s.node).indexOf(s) % 3) * .42 : 0; add(s.x, s.y + s.sy + (inner ? .06 + stag : .12), s.z, s.name, s.sub, inner ? .72 : 1); } }); data.frames.forEach(f => add(f.x, f.sy + 1.3, f.z, f.name, f.sub, 1.1));
    data.strides.forEach((s, r) => { const l = lg(s); add(-2.6, .4, data.zOf(r), Number.isInteger(l) ? 'P' + l : '/' + s, `${S.img / s}², stride ${s}`, 1.15); }); const back = data.zOf(0) - 3.4; add(data.neckX === null ? data.width / 2 : data.neckX / 2, .5, back, 'BACKBONE', '', 1.7); if (data.neckX !== null) add((data.neckX + data.lastX) / 2, .5, back, 'NECK', '', 1.7); add(data.lastX, 5.2, back, 'HEADS', '', 1.7);
    attr(mesh.labels, 'at', at, 3); attr(mesh.labels, 'cell', cell, 4); attr(mesh.labels, 'dim', dim, 3); mesh.labels.geometry.instanceCount = at.length / 3;
  }
  function marks() { const pos = [], col = [], W = [1, 1, 1], f = data.frames.find(x => x.node === S.sel); if (f) cube(pos, col, f.x, -.05, f.z, f.sx + .2, f.sy + .2, f.sz + .2, W); else data.solid.filter(s => s.node === S.sel).forEach(s => cube(pos, col, s.x, s.y - .08, s.z, s.sx + .2, s.sy + .18, s.sz + .2, W)); lineSet(mesh.mark, pos, col); }
  /* Pictures on the slabs: the real feature maps of a trained model, or the image averaged to that grid. */
  function faces() {
    const at = [], cell = [], dim = [], list = st.faces === 'plain' ? [] : data.solid.filter(s => s.face); if (list.length) { const x = ghost.canvas.getContext('2d'); x.imageSmoothingEnabled = false; list.slice(0, 256).forEach((s, i) => { const c = I.face(B.at(G(), s.node), st.faces), u = (i % 16) * 128, v = Math.floor(i / 16) * 128; if (!c) return; x.clearRect(u, v, 128, 128); x.drawImage(c, u + 1, v + 1, 126, 126); for (const d of [-1, 1]) { at.push(s.x + d * (s.sx / 2 + .012), s.y + s.sy / 2, s.z); cell.push((u + 1) / 2048, 1 - (v + 127) / 2048, 126 / 2048, 126 / 2048); dim.push(s.sz * .96, s.sy * .96, 1); } s.pic = at.length / 3 - 2; }); ghost.tex.needsUpdate = true; }
    if (at.length) { attr(mesh.faces, 'at', at, 3); attr(mesh.faces, 'cell', cell, 4); attr(mesh.faces, 'dim', dim, 3); } mesh.faces.geometry.instanceCount = at.length / 3; mesh.faces.visible = at.length > 0;
  }
  function paint() {
    const c = new T.Color(), at = {}; if (st.t !== null) data.steps.forEach((s, i) => s.keys.forEach(k => { at[k] = i; })); const cur = st.t === null ? 1e9 : Math.floor(st.t), dimA = mesh.faces.geometry.getAttribute('dim');
    data.solid.forEach(s => { const i = at[s.key] ?? -1, k = st.t === null ? 1 : i > cur ? .2 : i === cur ? 1.45 : .75; c.set(s.color).multiplyScalar(k * (s.dim ? .35 : 1)); mesh.slabs.setColorAt(s.i, c); if (s.pic !== undefined && dimA) { dimA.setZ(s.pic, Math.min(1.1, k)); dimA.setZ(s.pic + 1, Math.min(1.1, k)); } }); if (mesh.slabs.instanceColor) mesh.slabs.instanceColor.needsUpdate = true; if (dimA) dimA.needsUpdate = true;
    let n = 0; const M4 = new T.Matrix4(); if (st.t !== null) { const p = st.t - cur, nx = data.steps[cur + 1]; if (nx && p > 0) { const K = new Set(nx.keys); data.links.forEach(l => { if (!K.has(l.b)) return; for (const lag of [0, .08, .16, .24]) { const u = Math.min(1, p / .8) - lag; if (u > 0 && u < 1 && n < 400) { const [x, y, z] = l.at(u); const s = l.inner ? .6 : 1.25 - lag * 2; M4.makeScale(s, s, s).setPosition(x, y, z); mesh.pulses.setMatrixAt(n++, M4); } } }); } } mesh.pulses.count = n; mesh.pulses.instanceMatrix.needsUpdate = true; hud();
  }

  /* --- camera --- */
  function place() { const s = Math.sin(eye.ph), W = el.clientWidth || 1, H = el.clientHeight || 1; cam.aspect = W / H; cam.updateProjectionMatrix(); cam.position.set(eye.x + eye.r * s * Math.sin(eye.th), eye.y + eye.r * Math.cos(eye.ph), eye.z + eye.r * s * Math.cos(eye.th)); cam.lookAt(eye.x, eye.y, eye.z); const n = eye.r * .9, f = eye.r * 2.1 + 60; scene.fog.near = n; scene.fog.far = f; for (const m of [mesh.labels, mesh.faces]) { m.material.uniforms.near.value = n; m.material.uniforms.far.value = f; m.material.uniforms.least.value = 2 * Math.tan(cam.fov * Math.PI / 360) * 27 / H; } }
  function fit(only) {
    free = false; if (!only) { const tallView = el.clientWidth < el.clientHeight * 1.15; const pics = st.faces !== 'plain'; eye.th = tallView ? -1.02 : pics ? -.98 : -.55; eye.ph = tallView ? .82 : pics ? 1.02 : 1.06; }
    let x0 = -2.4, x1 = data.width + .3, z0 = -data.depth / 2 + .6, z1 = data.depth / 2 - .8, y1 = 4.2; if (only) { const L = data.solid.filter(s => s.node === only); if (L.length) { x0 = Math.min(...L.map(s => s.x - s.sx)) - 1.5; x1 = Math.max(...L.map(s => s.x + s.sx)) + 1.5; z0 = Math.min(...L.map(s => s.z - s.sz / 2)); z1 = Math.max(...L.map(s => s.z + s.sz / 2)); y1 = Math.max(...L.map(s => s.y + s.sy)) + 1.5; } }
    eye.x = (x0 + x1) / 2; eye.y = y1 * .36; eye.z = (z0 + z1) / 2; const P = []; for (const x of [x0, x1]) for (const y of [0, y1]) for (const z of [z0, z1]) P.push([x, y, z]); let lo = 3, hi = 600; for (let i = 0; i < 26; i++) { eye.r = (lo + hi) / 2; place(); cam.updateMatrixWorld(); const ok = P.every((p, k) => { if (!only && p[1] > 1 && p[0] > x0 + 1 && p[2] > z0 + 1) p = [p[0], 2, p[2]]; const v = new T.Vector3(...p).project(cam); return Math.abs(v.x) < .97 && Math.abs(v.y) < .93 && v.z < 1; }); ok ? hi = eye.r : lo = eye.r; } eye.r = hi; place(); draw1();
  }
  const pan = (dx, dy) => { const k = eye.r * .0011, c = Math.cos(eye.th), s = Math.sin(eye.th); eye.x -= dx * k * c + dy * k * s; eye.z += dx * k * s - dy * k * c; };
  function controls() {
    const P = new Map(); let moved = 0, span = 0, mid = null, tap = 0, tapId = null;
    el.addEventListener('pointerdown', e => { el.setPointerCapture(e.pointerId); P.set(e.pointerId, [e.clientX, e.clientY]); if (P.size === 1) moved = 0; span = 0; mid = null; });
    el.addEventListener('pointermove', e => { const o = P.get(e.pointerId); if (!o) return; const dx = e.clientX - o[0], dy = e.clientY - o[1]; moved += Math.abs(dx) + Math.abs(dy); if (moved > 5) free = true; P.set(e.pointerId, [e.clientX, e.clientY]);
      if (P.size === 1) { if (moved < 5) return; if (e.shiftKey || e.buttons & 6) pan(dx, dy); else { eye.th -= dx * .006; eye.ph = Math.min(1.53, Math.max(.12, eye.ph - dy * .006)); } } else { const [a, b] = [...P.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; if (span) { zoom(span / d); pan(m[0] - mid[0], m[1] - mid[1]); } span = d; mid = m; } place(); draw1(); });
    const up = e => { if (!P.delete(e.pointerId)) return; span = 0; if (P.size || moved > 6 || e.type !== 'pointerup') return; const id = pick(e.clientX, e.clientY), t = performance.now(); if (id && id === tapId && t - tap < 420) { tap = 0; toggle(id); return; } tap = t; tapId = id; if (id !== S.sel) { S.sel = id; S.whole = false; if (S.tab !== 'ablate') S.tab = 'block'; panel(); store(); draw(); } };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up); el.addEventListener('contextmenu', e => e.preventDefault()); el.addEventListener('wheel', e => { e.preventDefault(); free = true; zoom(Math.exp(Math.sign(e.deltaY) * Math.min(60, Math.abs(e.deltaY)) * .0022)); place(); draw1(); }, { passive: false });
    el.addEventListener('keydown', e => { const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key], g = G(); if (d) { e.preventDefault(); const i = Math.min(g.nodes.length - 1, Math.max(0, (S.sel ? B.at(g, S.sel) : -1) + d)); S.sel = g.nodes[i].id; panel(); draw(); } if (e.key === 'Enter' && S.sel) toggle(S.sel); });
  }
  const zoom = k => { eye.r = Math.min(500, Math.max(3, eye.r * k)); };
  function pick(x, y) { const b = el.getBoundingClientRect(), r = new T.Raycaster(); r.setFromCamera(new T.Vector2((x - b.left) / b.width * 2 - 1, 1 - (y - b.top) / b.height * 2), cam); const h = r.intersectObject(mesh.slabs)[0]; return h ? data.solid[h.instanceId].node : null; }
  function toggle(id) { st.open.has(id) ? st.open.delete(id) : st.open.add(id); S.sel = id; draw(); panel(); }

  /* --- frame loop: sleeps when nothing moves --- */
  const goal = id => st.open.has(id) ? 1 : st.explode;
  function loop(t) {
    raf = 0; if (S.view !== '3d' || broken) return; const dt = Math.min(.1, (t - last) / 1000 || .016); if (last && t - last < 200) fps = fps ? fps * .9 + .1 / dt : 1 / dt; last = t; let move = false, shape = false;
    G().nodes.forEach(n => { const g = goal(n.id), v = now[n.id] || 0; if (Math.abs(g - v) < .004) { if (v !== g) { now[n.id] = g; shape = true; } return; } now[n.id] = calm.matches ? g : v + (g - v) * Math.min(1, dt * 9); shape = move = true; });
    if (shape) { const n = data?.steps.length; rebuild(); if (!free) { const one = [...st.open]; fit(one.length === 1 && !st.explode ? one[0] : null); } if (st.t !== null && n && data.steps.length !== n) st.t = Math.min(st.t, data.steps.length - 1); if (!move) controlsUI(); }
    if (st.play) { st.t = (st.t ?? -1) + dt * (calm.matches ? 1.4 : 2.1); if (st.t >= data.steps.length - 1) { st.t = data.steps.length - 1; st.play = false; controlsUI(); } else move = true; if (calm.matches) { const k = st.t; st.t = Math.floor(k); paint(); st.t = k; } else paint(); const s = $('scrub'); if (s) s.value = Math.max(0, Math.floor(st.t)); }
    R.render(scene, cam); drawn = R.info.render.calls; if (move) ask(); else last = 0; hud();
  }
  const ask = () => { if (!raf) raf = requestAnimationFrame(loop); }, draw1 = ask, stop = () => { cancelAnimationFrame(raf); raf = 0; };
  function hud() {
    const h = $('hud'); if (!h || !data) return; const i = st.t === null ? null : Math.max(0, Math.floor(st.t)), s = i === null ? null : data.steps[i], id = s ? s.node : S.sel, n = id && G().nodes.find(x => x.id === id), r = n && ev.nodes[id]; let t = 'Tap a block. Tap it twice to take it apart.';
    if (n) { const op = s && data.byKey[s.keys[0]]?.title, d = I.reference(), c = r.stride ? d.px / r.stride : null; t = `${s ? `Step ${i + 1} of ${data.steps.length}  ` : ''}${B.at(G(), id)} ${short(n.module)}${op ? ` > ${op}` : ''}\n${op ? data.byKey[s.keys[0]].out.join(' × ') : r.out ? n.module === 'Detect' ? N(r.out[1]) + ' candidate boxes' : r.out.join(' × ') : 'error'}${r.stride ? `\n${d.name}: ${c.toFixed(1)} cells here` : ''}`; }
    h.textContent = t; const f = $('fps'); if (f) f.textContent = `${data.solid.length} slabs, ${drawn} draw calls${fps && last ? `, ${Math.round(fps)} fps` : ''}`;
  }

  /* --- called by the page --- */
  function controlsUI() {
    const b = $('bar3'); if (!b || !data) return; const maps = I.hasMaps(), sc = (id, k) => document.activeElement?.id === id; const f = document.activeElement?.id;
    b.innerHTML = `<div><button id="play3" aria-label="${st.play ? 'Pause' : 'Play the forward pass'}">${st.play ? 'Pause' : 'Play'}</button><button id="back3" aria-label="Step back">‹</button><input type="range" id="scrub" aria-label="Step of the forward pass" min="0" max="${data.steps.length - 1}" value="${st.t === null ? 0 : Math.max(0, Math.floor(st.t))}"><button id="fwd3" aria-label="Step forward">›</button>${st.t !== null ? '<button id="end3">Light all</button>' : ''}${st.t !== null && !st.play && kernelable(G().nodes.find(n => n.id === data.steps[Math.max(0, Math.floor(st.t))]?.node)) ? '<button id="kern3">Watch the kernel</button>' : ''}</div><div><label for="boom">Take apart</label><input type="range" id="boom" min="0" max="100" value="${Math.round(st.explode * 100)}"><select id="face3" aria-label="Picture on the blocks"><option value="plain">Plain blocks</option><option value="grid"${st.faces === 'grid' ? ' selected' : ''}>Image detail</option><option value="map"${st.faces === 'map' ? ' selected' : ''}${maps ? '' : ' disabled'}>Feature maps${maps ? '' : ' (needs a model)'}</option></select><button id="big3" aria-pressed="${st.big}">${st.big ? 'Show panel' : 'Full view'}</button></div>`; if (f) $(f)?.focus?.({ preventScroll: true });
  }
  async function show() {
    if (!T && !broken) { $('hud').textContent = 'Loading the 3D view'; await boot(); } if (S.view !== '3d') return; if (broken) { S.view = 'net'; draw(); return say(`3D is not available: ${broken}. The 2D view shows the same network.`, true); }
    const id = B.canonical(G()) + S.img + G().nodes.map(n => n.id).join(), size = $('three').clientWidth + 'x' + $('three').clientHeight; if (size !== sizeKey) { sizeKey = size; R.setSize($('three').clientWidth, $('three').clientHeight, false); }
    const ids = new Set(G().nodes.map(n => n.id)); for (const k in now) if (!ids.has(k)) delete now[k]; st.open.forEach(k => { if (!ids.has(k)) st.open.delete(k); });
    if (id !== key || !data) { key = id; st.t = null; st.play = false; rebuild(); controlsUI(); const g = G().nodes.length + '/' + S.baseName; if (!fitted) { fitted = g; if (matchMedia('(max-width:900px)').matches && !st.big) { act('big3'); sizeKey = ''; return show(); } fit(); } } else { tubes(); marks(); if (!$('scrub')) controlsUI(); } place(); hud(); ask();
  }
  function setFaces(m) { st.faces = m; if (!free && data) fit(); if (m === 'map') I.allMaps().then(() => { if (data) { faces(); paint(); ask(); } }); else { faces(); paint(); ask(); } }
  function act(id, v) {
    if (id === 'play3') { if (!st.play && (st.t === null || st.t >= data.steps.length - 1)) st.t = 0; st.play = !st.play; last = 0; controlsUI(); paint(); ask(); } else if (id === 'back3' || id === 'fwd3' || id === 'scrub') { st.play = false; st.t = Math.min(data.steps.length - 1, Math.max(0, id === 'scrub' ? +v : (st.t === null ? -1 : Math.floor(st.t)) + (id === 'fwd3' ? 1 : -1))); paint(); if (id === 'scrub') { if (!$('end3')) controlsUI(); } else controlsUI(); ask(); }
    else if (id === 'kern3') { const nid = data.steps[Math.max(0, Math.floor(st.t ?? 0))]?.node; if (nid) openKernel(nid); }
    else if (id === 'end3') { st.t = null; st.play = false; paint(); controlsUI(); ask(); } else if (id === 'boom') { st.explode = v / 100; if (!st.explode) st.open.clear(); ask(); } else if (id === 'face3') setFaces(v); else if (id === 'big3') { st.big = !st.big; document.body.classList.toggle('big', st.big); controlsUI(); if (!free) setTimeout(() => { if (S.view === '3d' && data) fit(); }, 60); }
  }
  function theme() { if (!R) return; FLOOR = floorNow(); R.setClearColor(FLOOR); scene.fog.color.set(FLOOR); if (data) rebuild(); if (typeof ask === 'function') ask(); }
  return { theme, show, act, fit: () => { if (data) fit(st.open.size === 1 && !st.explode && !wholeNext ? [...st.open][0] : null); wholeNext = !wholeNext; }, zoom: k => { free = true; zoom(k); place(); ask(); }, stop, toggle, st, refreshFaces: () => { if (data && S.view === '3d') { faces(); paint(); controlsUI(); ask(); } }, leave: () => { st.play = false; document.body.classList.remove('big'); st.big = false; stop(); }, debug: () => ({ data, calls: drawn, now, eye, broken, info: R?.info.render, pick, project: k => { const s = data.byKey[k], v = new T.Vector3(s.x, s.y + s.sy / 2, s.z).project(cam), b = el.getBoundingClientRect(); return [b.left + (v.x + 1) / 2 * b.width, b.top + (1 - v.y) / 2 * b.height]; } }) };
})();
$('three').addEventListener('click', e => { const b = e.target.closest('button'); if (b) D3.act(b.id); });
$('three').addEventListener('input', e => { if (e.target.type === 'range') D3.act(e.target.id, e.target.value); });
$('three').addEventListener('change', e => { if (e.target.id === 'face3') D3.act('face3', e.target.value); });
