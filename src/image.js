/* ---------- image view: labels, stages, detections ---------- */
const V = Vision, I = (() => {
  const st = { page: 'one', refs: null, img: null, labels: [], fromFile: false, names: [], sel: 0, mode: 'photo', stage: 0, channel: 'all', conf: .25, iou: .5, clear: 2, lost: 1, model: null, res: null, judged: null, busy: '', sizes: null, map: null };
  const RAMP = [[3, 3, 18], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], WORD = { clear: 'Clear', risk: 'At-Risk', lost: 'Lost', found: 'Found', loose: 'Badly placed', class: 'Wrong class', missed: 'Missed', extra: 'False alarm' }, TINT = { clear: '#34d399', found: '#34d399', risk: '#fbbf24', loose: '#fbbf24', lost: '#ff5c70', missed: '#ff5c70', class: '#c4a7ff', none: '#ffffff' };
  const cname = c => st.names[c] ? String(st.names[c]).replace(/_/g, ' ') : `class ${c}`, pill = (k, t) => `<span class="pill ${k}">${esc(t ?? WORD[k])}</span>`;
  const mk = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
  const netSize = () => st.model && !st.model.info.dynamic ? [st.model.info.iw, st.model.info.ih] : [S.img, S.img];
  const finest = () => ev.strides.length ? Math.min(...ev.strides) : 8;
  const stat = (l, s, scale) => V.status(V.cells(l, scale, s), st.clear, st.lost);
  let lbKey = '', lb = null, inputPic = null, avg = {};
  function input() {
    const [iw, ih] = netSize(), key = [st.img.id, iw, ih].join(); if (key === lbKey) return lb;
    lb = V.letterbox(st.img.rgba, st.img.W, st.img.H, iw, ih); lbKey = key; avg = {}; inputPic = mk(iw, ih); const d = new ImageData(iw, ih), n = iw * ih; for (let i = 0; i < n; i++) { d.data[4 * i] = lb.data[i] * 255; d.data[4 * i + 1] = lb.data[n + i] * 255; d.data[4 * i + 2] = lb.data[2 * n + i] * 255; d.data[4 * i + 3] = 255; } inputPic.getContext('2d').putImageData(d, 0, 0); return lb;
  }
  const average = s => avg[s] ||= (() => { const a = V.averaged(input(), s), c = mk(a.w, a.h); c.getContext('2d').putImageData(new ImageData(a.data, a.w, a.h), 0, 0); return c; })();

  /* --- pictures --- */
  function setImage(canvas, name, sample) {
    const W = canvas.width, H = canvas.height; st.img = { W, H, canvas, name, sample, id: (st.img?.id || 0) + 1, rgba: canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, W, H).data };
    st.res = st.judged = st.map = null; st.sel = 0; st.fromFile = false; if (st.mode === 'map') st.mode = 'photo';
  }
  function practice() { const c = mk(2560, 1920), l = drawBoard(c.getContext('2d', { willReadFrequently: true }), 2560, 1920, 7, 9); setImage(c, 'Practice board', true); if (!st.model) st.names = DEFECTS; st.labels = l.map(x => V.toPixels(x, 2560, 1920)); st.fromFile = true; }
  function open() { if (!st.img) practice(); }
  const readLabels = async f => { const t = await f.text(); if (!/\.xml$/i.test(f.name)) return V.parseLabels(t); const names = Array.from(st.names, n => n ?? ''), v = V.parseVOC(t, names); st.names = names; return v.labels; };
  const relabel = () => st.labels.forEach(l => { if (l.name) { const k = V.nameIndex(st.names, l.name); if (k >= 0) l.cls = k; } });
  async function files(list) {
    if (st.page === 'set') return setFiles(list, false);
    const all = [...list], ext = f => f.name.split('.').pop().toLowerCase(), stem = f => f.name.replace(/\.[^.]*$/, ''), pics = all.filter(f => /^image\//.test(f.type) || /^(jpe?g|png|webp|bmp)$/.test(ext(f))), txt = all.filter(f => /^(txt|xml)$/.test(ext(f))), yml = all.filter(f => /^ya?ml$/.test(ext(f))), mods = all.filter(f => /^(onnx|pt|pth)$/.test(ext(f)));
    try {
      if (!all.length) return; let done = [];
      for (const f of yml) { const d = B.parseYAML(await f.text()), n = d?.names; if (!n) throw new Error(`${f.name} has no "names" list.`); st.names = Array.isArray(n) ? n : Object.assign([], n); done.push('Class names read'); }
      if (pics.length) {
        let b; try { b = await createImageBitmap(pics[0]); } catch { throw new Error(`${pics[0].name} could not be read as an image. Use JPG, PNG, WebP or BMP.`); }
        const k = Math.min(1, Math.sqrt(16e6 / (b.width * b.height))), c = mk(Math.round(b.width * k), Math.round(b.height * k)); c.getContext('2d', { willReadFrequently: true }).drawImage(b, 0, 0, c.width, c.height); b.close?.();
        const wasSample = st.img?.sample; setImage(c, pics[0].name, false); st.labels = []; if (wasSample && !st.model && !yml.length) st.names = []; done.push(`Opened ${pics[0].name}${k < 1 ? ', reduced to 16 megapixels' : ''}`);
      }
      const names = txt.find(f => /^(classes|names)\.txt$/i.test(f.name)), lab = txt.filter(f => f !== names);
      if (names) { st.names = (await names.text()).split(/\r?\n/).map(s => s.trim()).filter(Boolean); done.push('Class names read'); }
      const mine = lab.find(f => pics[0] && stem(f) === stem(pics[0])) || (lab.length === 1 ? lab[0] : null);
      if (mine) { if (st.img.sample) throw new Error('Add your image together with its label file, or add the image first.'); st.labels = (await readLabels(mine)).map(x => V.toPixels(x, st.img.W, st.img.H)); st.fromFile = true; st.res && judge(); done.push(`${st.labels.length} labelled defect${st.labels.length === 1 ? '' : 's'}`); if (pics[0] && stem(mine) !== stem(pics[0])) done.push(`note that ${mine.name} has a different name from the image`); }
      else if (lab.length > 1) { const s = []; for (const f of lab) try { s.push(...await readLabels(f)); } catch (e) { throw new Error(`${f.name}: ${e.message}`); } st.sizes = { files: lab.length, list: s }; done.push(`${s.length} defects in ${lab.length} label files measured`); }
      if (pics[0] && !st.fromFile) done.push('no label file with it yet');
      if (done.length) say(done.join('. ')); draw(); panel();
      if (mods.length) await addModel(await mods[0].arrayBuffer(), mods[0].name); else if (st.model && (pics.length || mine)) await run();
    } catch (e) { say(e.message, true); panel(); }
  }

  /* --- model --- */
  let worker = null, starting = null, seq = 0; const wait = {};
  async function start() { worker = LOCAL ? await localWorker() : new Worker('infer.js', { type: 'module' }); worker.onmessage = e => { const m = e.data, w = wait[m.id]; if (!w) return; if (m.type === 'progress') { busy(m.text); return; } delete wait[m.id]; m.type === 'error' ? w[1](new Error(m.text)) : w[0](m); }; worker.onerror = () => { Object.values(wait).forEach(w => w[1](new Error('Models cannot run in this browser from a downloaded copy. Open the online version of YOLOscope.'))); for (const k in wait) delete wait[k]; worker = null; }; }
  async function call(type, data = {}, move = []) {
    if (!worker) await (starting ||= start().finally(() => { starting = null; }));
    return new Promise((ok, no) => { const id = ++seq; wait[id] = [ok, no]; worker.postMessage({ id, type, ...data }, move); });
  }
  const busy = t => { st.busy = t; const e = $('busy'); if (e) { e.textContent = t; e.hidden = !t; } };
  async function addModel(buf, name, sample) {
    busy('Opening the model');
    try {
      if (/\.(pt|pth)$/i.test(name)) { busy('The Python helper is turning the .pt file into ONNX'); buf = await window.BenchHelper.toOnnx(buf, name); name = name.replace(/\.(pt|pth)$/i, '.onnx'); busy('Opening the model'); }
      const { info } = await call('load', { model: buf }, [buf]); st.model = { info, name, sample }; st.names = Object.assign([], info.names); relabel(); st.res = st.judged = st.map = null;
      if (!info.dynamic && info.iw === info.ih && [320, 640, 960, 1280].includes(info.iw) && S.img !== info.iw) { S.img = info.iw; refresh(); }
      await run();
    } catch (e) { busy(''); say(e.message, true); panel(); }
  }
  async function practiceModel() {
    busy('Loading the practice model (about 16 MB)');
    try { const b = atob(await practiceText()), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); await addModel(a.buffer, 'Practice model', true); } catch (e) { busy(''); say(e?.incomplete ? e.message : 'The practice model could not be loaded here.', true); }
  }
  async function run() {
    if (!st.model || !st.img) return; busy('Running the model on this image'); const imgId = st.img.id;
    try {
      const l = input(), f = l.fit, nx = x => (x * f.r + f.left) / f.iw, ny = y => (y * f.r + f.top) / f.ih, data = l.data.slice();
      const m = await call('run', { data, iw: f.iw, ih: f.ih, boxes: st.labels.map(b => [nx(b.x0), ny(b.y0), nx(b.x1), ny(b.y1)]), area: [f.left / f.iw, f.top / f.ih, (f.left + f.nw) / f.iw, (f.top + f.nh) / f.ih] }, [data.buffer]);
      if (imgId !== st.img.id) return; const inf0 = st.model.info, ex0 = inf0.task === 'pose' && inf0.kpt ? inf0.kpt[0] * (inf0.kpt[1] || 3) : m.protoDims ? m.protoDims[0] : 0, e2e = inf0.e2e || inf0.nms || (m.dims[2] === 6 + ex0 && m.dims[1] <= 300);
      if (m.dims.length !== 3) throw new Error('The model output has an unknown layout.');
      const inf = st.model.info, K = inf.task === 'pose' && inf.kpt ? inf.kpt[0] * (inf.kpt[1] || 3) : 0, extra = K || (m.protoDims ? m.protoDims[0] : 0);
      st.res = { raw: V.decode(m.out, m.dims, f, st.img.W, st.img.H, e2e, extra), stages: m.stages, ms: m.ms, task: inf.task, kpt: inf.kpt, protos: m.protos || null, protoDims: m.protoDims || null }; st.res.masks = null; judge(); st.map = null; busy('');
      const j = st.judged; say(st.labels.length ? `Model finished: ${j.tp} of ${j.labels.length} defects found` : `Model finished: ${j.dets.length} detections`); await loadMap(); draw(); panel();
    } catch (e) { busy(''); say(e.message, true); panel(); }
  }
  function judge() { const dets = V.detections(st.res.raw, st.conf); st.judged = { dets, ...V.judge(st.labels, dets, st.iou, st.res.raw) }; }
  async function loadMap() {
    if (st.mode !== 'map' || !st.res) return; const s = st.res.stages.find(x => x.i === st.stage) || st.res.stages[0]; if (!s) return; st.stage = s.i;
    const channel = st.channel === 'best' && s.signal[st.sel] ? s.signal[st.sel].channel : null; try { const m = await call('map', { block: s.i, channel }); st.map = m; draw(); } catch (e) { say(e.message, true); }
  }
  /* Does the trained network have the same stages as the graph in YOLOscope? */
  function sameNetwork() { if (!st.res) return null; const g = G(), e = B.evaluate(g, netSize()[0]); if (st.model.info.blocks !== g.nodes.length || !st.res.stages.length) return st.res.stages.length ? false : null; return st.res.stages.every(s => (e.nodes[g.nodes[s.i].id].out || []).join() === s.shape.join()); }

  function tint(m) {
    const s = Float32Array.from(m.map).sort(), lo = s[Math.floor(s.length * .01)], hi = s[Math.ceil(s.length * .995) - 1], d = new ImageData(m.w, m.h), c = mk(m.w, m.h);
    for (let i = 0; i < m.map.length; i++) { const t = Math.min(1, Math.max(0, (m.map[i] - lo) / (hi - lo || 1))) * 4, k = Math.min(3, Math.floor(t)), q = t - k; for (let j = 0; j < 3; j++) d.data[4 * i + j] = RAMP[k][j] * (1 - q) + RAMP[k + 1][j] * q; d.data[4 * i + 3] = 255; } c.getContext('2d').putImageData(d, 0, 0); return c;
  }
  /* --- drawing --- */
  function draw() {
    if (S.view === 'photo') { const set = st.page === 'set'; $('sheet').hidden = !set; $('photo').hidden = set; $('zoom').hidden = set; if (set) return drawSheet(); }
    if (S.view !== 'photo' || !st.img) return; const { W, H, canvas } = st.img, view = $('view'), box = $('photo');
    if (box.dataset.id !== String(st.img.id)) { box.innerHTML = '<canvas id="pic"></canvas><canvas id="heat"></canvas><svg id="marks"></svg>'; box.dataset.id = st.img.id; const p = $('pic'); p.width = W; p.height = H; p.getContext('2d').drawImage(canvas, 0, 0); $('marks').addEventListener('click', e => { const i = e.target.dataset?.i; if (i !== undefined) pick(+i); }); }
    lastFit = Math.min(view.clientWidth / W, view.clientHeight / H); const z = lastZ = S.zoom && S.zoom !== 'all' ? S.zoom : lastFit; box.style.width = W * z + 'px'; box.style.height = H * z + 'px';
    const heat = $('heat'), f = input().fit; let on = false;
    const place = () => { heat.style.cssText = `left:${-f.left / f.r / W * 100}%;top:${-f.top / f.r / H * 100}%;width:${f.iw / f.r / W * 100}%;height:${f.ih / f.r / H * 100}%;right:auto;bottom:auto`; };
    if (st.mode === 'grid') { const a = average(strideOf(st.stage)); heat.width = a.width; heat.height = a.height; heat.getContext('2d').drawImage(a, 0, 0); place(); on = true; }
    else if (st.mode === 'map' && st.map) {
      heat.width = st.map.w; heat.height = st.map.h; heat.getContext('2d').drawImage(tint(st.map), 0, 0); place(); on = true;
    }
    heat.hidden = !on; heat.style.opacity = st.mode === 'map' ? .88 : 1; const scale = f.r, fs = 14 / z, sv = $('marks'); sv.setAttribute('viewBox', `0 0 ${W} ${H}`); let o = '';
    if (st.judged && st.res?.task === 'segment' && st.res.protos) o += masksSVG(st.judged.dets, f);
    if (st.judged && st.res?.task === 'pose' && st.res.kpt) o += posesSVG(st.judged.dets, fs);
    if (st.judged) st.judged.dets.forEach((d, k) => { const x = st.labels.length && st.judged.extra.find(e => e.k === k); o += `<rect class="pred" x="${d.x0}" y="${d.y0}" width="${d.x1 - d.x0}" height="${d.y1 - d.y0}" stroke="${x ? '#38bdf8' : '#ffffff'}"/>`; if (x) o += `<text x="${d.x0}" y="${d.y1 + fs}" fill="#7dd3fc" stroke="#090d16" stroke-width="${fs / 5}" paint-order="stroke" style="font:700 ${fs}px var(--mono)">?</text>`; });
    st.labels.forEach((l, i) => { const k = st.judged ? st.judged.labels[i].state : stat(l, finest(), scale), p = 3 / z; o += `<rect class="gt${i === st.sel ? ' on' : ''}" data-i="${i}" x="${l.x0 - p}" y="${l.y0 - p}" width="${l.x1 - l.x0 + 2 * p}" height="${l.y1 - l.y0 + 2 * p}" stroke="${TINT[k]}"><title>${i + 1}. ${esc(cname(l.cls))}: ${WORD[k]}</title></rect><text x="${l.x0 - p}" y="${l.y0 - 6 / z}" fill="${TINT[k]}" stroke="#090d16" stroke-width="${fs / 5}" paint-order="stroke" style="font:700 ${fs}px var(--mono)">${i + 1}</text>`; });
    sv.innerHTML = o + tags(fs);
  }
  /* segmentation masks of the kept boxes, drawn once into one picture the size of the network input */
  const PAL = ['#ff7043', '#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#f472b6', '#22d3ee', '#a3e635'];
  function masksSVG(dets, f) {
    const r = st.res; if (!r.masks) { const [, mh, mw] = r.protoDims, c = mk(mw, mh), x = c.getContext('2d'), img = x.createImageData(mw, mh);
      dets.forEach((d, k) => { const { m } = V.maskOf(r.raw, d.i, r.protos, r.protoDims), col = PAL[k % PAL.length], R = parseInt(col.slice(1, 3), 16), G2 = parseInt(col.slice(3, 5), 16), Bc = parseInt(col.slice(5, 7), 16); for (let p = 0; p < m.length; p++) if (m[p]) { img.data[4 * p] = R; img.data[4 * p + 1] = G2; img.data[4 * p + 2] = Bc; img.data[4 * p + 3] = 120; } });
      x.putImageData(img, 0, 0); r.masks = c.toDataURL(); r.maskCount = dets.length; }
    return `<image href="${r.masks}" x="${-f.left / f.r}" y="${-f.top / f.r}" width="${f.iw / f.r}" height="${f.ih / f.r}" preserveAspectRatio="none" style="image-rendering:pixelated;pointer-events:none"/>`;
  }
  /* COCO person skeleton, used when the model has 17 keypoints */
  const BONES = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]];
  function posesSVG(dets, fs) {
    const r = st.res, [K, dim] = [r.kpt[0], r.kpt[1] || 3]; let o = '';
    dets.forEach((d, k) => { const p = V.keypoints(r.raw, d.i, K, dim), col = PAL[k % PAL.length], ok = q => q.v > .5;
      if (K === 17) BONES.forEach(([a, b]) => { if (ok(p[a]) && ok(p[b])) o += `<line x1="${p[a].x}" y1="${p[a].y}" x2="${p[b].x}" y2="${p[b].y}" stroke="${col}" stroke-width="${fs / 4}" stroke-linecap="round" style="pointer-events:none"/>`; });
      p.forEach((q, j) => { if (ok(q)) o += `<circle cx="${q.x}" cy="${q.y}" r="${fs / 3}" fill="${col}" stroke="#090d16" stroke-width="${fs / 10}" style="pointer-events:none"><title>keypoint ${j + 1}, ${q.v.toFixed(2)}</title></circle>`; }); });
    return o;
  }
  function pick(i) { st.sel = i; const l = st.labels[i], z = lastZ, v = $('view'); if (z > lastFit * 1.05) v.scrollTo((l.x0 + l.x1) / 2 * z - v.clientWidth / 2, (l.y0 + l.y1) / 2 * z - v.clientHeight / 2); if (st.mode === 'map' && st.channel === 'best') loadMap(); draw(); panel(); $('defect')?.scrollIntoView({ block: 'nearest' }); }
  function strideOf(i) { const s = st.res?.stages.find(x => x.i === i); if (s) return netSize()[1] / s.shape[1]; const n = G().nodes[i]; return n && ev.nodes[n.id].stride || 8; }
  const stageCount = () => st.res?.stages.length ? st.res.stages[st.res.stages.length - 1].i + 1 : G().nodes.length - 1;
  function stageName(i) { const same = !st.res || sameNetwork() !== false, n = same && G().nodes[i], s = st.res?.stages.find(x => x.i === i), shape = s ? s.shape : n && ev.nodes[n.id].out, l = Math.log2(strideOf(i)); return { t: `Block ${i}${n ? ', ' + short(n.module) : ''}`, sub: `${n ? { backbone: 'Backbone', neck: 'Neck' }[n.section] + ', ' : ''}${Number.isInteger(l) ? 'P' + l : ''}${shape ? `, ${shape[0]} maps of ${shape[1]} × ${shape[2]}` : ''}. One cell covers ${+(strideOf(i) / input().fit.r).toFixed(1)} px of your image.` }; }

  /* --- panel --- */
  const verdict = l => l.state === 'found' ? `IoU ${l.iou.toFixed(2)}, confidence ${st.judged.dets[l.det].conf.toFixed(2)}` : l.state === 'loose' ? `Right class, but the box overlaps too little: IoU ${l.iou.toFixed(2)}` : l.state === 'class' ? `Seen as ${esc(cname(st.judged.dets[l.det].cls))}, IoU ${l.iou.toFixed(2)}` : l.hint > .001 ? `The best matching box had only ${l.hint.toFixed(l.hint < .01 ? 3 : 2)} confidence` : 'No matching box at any confidence';
  function panelHTML() {
    if (st.page === 'set') return setPanel();
    if (!st.img) return '<p>Loading</p>'; const { W, H, sample, name } = st.img, f = input().fit, scale = f.r, fin = finest(), j = st.judged, L = st.labels, same = sameNetwork();
    let o = `${pages()}<h2>Image</h2><p class="dim">${sample ? 'Practice board, drawn by YOLOscope. It is not a real PCB.' : `${esc(name)}, ${W} × ${H} px.`}${st.model ? ` Model: ${esc(st.model.name)}${st.model.sample ? ', trained only on drawn boards, so do not use it on real ones' : ''}.` : ''}</p>
    <div class="row"><button data-i="files" style="flex:1">Add image and labels</button><button data-i="model" style="flex:1">Add trained model</button></div><input type="file" id="ifiles" multiple accept="image/*,.txt,.xml,.yaml,.yml" hidden><input type="file" id="imodel" hidden>
    <div class="row">${st.model?.sample ? '' : sample ? '<button data-i="trymodel">Try the practice model</button>' : ''}${sample ? '' : '<button data-i="practice">Back to the practice board</button>'}</div>
    <p id="busy" class="alert" style="border-color:#3b82f6;color:var(--ink)"${st.busy ? '' : ' hidden'}>${esc(st.busy)}</p><p class="dim small">Select the image and its label file together (YOLO .txt or Pascal VOC .xml). A trained model must be ONNX: <span class="num">yolo export model=best.pt format=onnx</span>. Files stay on this device.</p>`;
    if (st.res?.task === 'pose' && st.judged) o += `<p class="dim small">Pose model: ${st.res.kpt?.[0] || '?'} keypoints per object. A dot is drawn where the model is at least half sure the point is visible${st.res.kpt?.[0] === 17 ? ', joined as a body skeleton' : ''}.</p>`;
    if (st.res?.task === 'segment' && st.judged) o += `<p class="dim small">Segmentation model: each found object also gets a mask, its exact pixels, in the colour of its box. Masks are worked out at ${st.res.protoDims?.[2]} × ${st.res.protoDims?.[1]}, a quarter of the network input.</p>`;
    if (same === false && !learn()) o += '<div class="alert">This trained model is not the network now in YOLOscope. Its detections and feature maps are its own, and they say nothing about your edited version until you train that one.</div>';
    if (st.res && !st.res.stages.length) o += '<div class="alert">This file does not name its stages, so detections work but feature maps are not available. Export it with Ultralytics to get them.</div>';
    if (j) {
      const c = k => j.labels.filter(l => l.state === k).length, alarms = j.extra.length;
      o += `<h3>${L.length ? `${j.tp} of ${L.length} defects found` : `${j.dets.length} detections, no labels to compare with`}</h3>${L.length ? `<div class="sum">${['found', 'loose', 'class', 'missed'].map(k => c(k) ? pill(k, `${c(k)} ${WORD[k].toLowerCase()}`) : '').join('')}${alarms ? pill('extra', `${alarms} false alarm${alarms > 1 ? 's' : ''}`) : ''}</div><p class="dim small">Measured on this one image: precision ${j.precision === null ? 'none' : j.precision.toFixed(2)}, recall ${j.recall.toFixed(2)}. The model took ${(st.res.ms / 1000).toFixed(1)} s here, which is not an edge speed.</p>` : ''}`;
    } else if (L.length) { const c = k => L.filter(l => stat(l, fin, scale) === k).length; o += `<h3>What could be missed</h3><div class="sum">${['clear', 'risk', 'lost'].map(k => pill(k, `${c(k)} ${WORD[k]}`)).join('')}</div><p class="dim small">Heuristic: counted from defect size at your finest output (P${Math.log2(fin)}), not from a model. Lost means smaller than one cell. It is a warning, not proof.</p>`; }
    const sn = stageName(Math.min(st.stage, stageCount() - 1)), sg = st.res?.stages.find(s => s.i === st.stage);
    o += `<h3>Follow the image through the network</h3><div class="seg"><button data-m="photo" aria-pressed="${st.mode === 'photo'}">Photo</button><button data-m="grid" aria-pressed="${st.mode === 'grid'}">Grid detail</button><button data-m="map" aria-pressed="${st.mode === 'map'}"${st.res?.stages.length ? '' : ' disabled'} style="border-left:0">Feature map</button></div>
    ${st.mode === 'photo' ? `<p class="dim small">The photo with your labels${j ? ', and dashed boxes for detections' : ''}. ${st.res ? '' : 'Feature maps need a trained model.'}</p>` : `<div class="row" style="flex-wrap:nowrap"><button data-i="prev" aria-label="Previous stage">‹</button><input type="range" id="stagepos" aria-label="Stage" min="0" max="${stageCount() - 1}" value="${st.stage}"><button data-i="next" aria-label="Next stage">›</button></div><p><b>${esc(sn.t)}</b><br><span class="dim small">${sn.sub}</span></p>`}
    ${st.mode === 'grid' ? '<p class="dim small">Your pixels averaged to the size of this map, to show how coarse it is. This is not network output.</p>' : ''}${st.mode === 'map' ? `<div class="f"><label for="chan">Show</label><select id="chan"><option value="all">all channels, mean</option><option value="best"${st.channel === 'best' ? ' selected' : ''}${L.length ? '' : ' disabled'}>best channel for defect ${st.sel + 1}</option></select></div><p class="dim small">Real activations from your model. Bright means a strong response.${sg && st.channel === 'best' && sg.signal[st.sel] ? ` Channel ${sg.signal[st.sel].channel}.` : ''}</p>` : ''}`;
    if (L.length) {
      o += `<h3>Defects</h3><div class="defs">${L.map((l, i) => { const k = j ? j.labels[i].state : stat(l, fin, scale); return `<button data-d="${i}" aria-pressed="${i === st.sel}"><span>${i + 1}. ${esc(cname(l.cls))}</span>${pill(k)}<small>${j ? verdict(j.labels[i]) : `${Math.round(l.x1 - l.x0)} × ${Math.round(l.y1 - l.y0)} px, ${V.cells(l, scale, fin).toFixed(1)} cells at P${Math.log2(fin)}`}</small></button>`; }).join('')}</div>`;
      const l = L[st.sel]; o += `<div id="defect"><h3>Defect ${st.sel + 1} through the scales</h3><div class="crops">${[['photo', 'Your photo', ''], ['in', `Input ${f.iw}`, `${(Math.min(l.x1 - l.x0, l.y1 - l.y0) * scale).toFixed(1)} px`], ...V.LEVELS.map(s => [s, `P${Math.log2(s)}${ev.strides.includes(s) ? ', output' : ''}`, `${V.cells(l, scale, s).toFixed(2)} cells ${pill(stat(l, s, scale))}`])].map(([k, t, c]) => `<figure><canvas data-crop="${k}" width="120" height="120" role="img" aria-label="Defect at ${t}"></canvas><figcaption>${t}<br>${c}</figcaption></figure>`).join('')}</div><p class="dim small">P2 to P5 show averaged pixels. Sizes are exact, the ratings are a rule of thumb.</p></div>${closeHTML()}${binsHTML()}`;
      if (st.res?.stages.length && st.res.stages[0].signal[st.sel]) {
        const v = st.res.stages.map(s => s.signal[st.sel].v), mx = Math.max(3, ...v.map(x => x ?? 0));
        o += `<h3>Where defect ${st.sel + 1} stands out</h3><p class="dim small">Measured in your model: how different the defect is from its surroundings, divided by the same figure for 40 random places on this board. The white line is 1, no different from the board. This is YOLOscope's own measure, not a standard one, and a low figure does not prove that the model cannot see the defect. Tap a stage to see it.</p><div class="sig">${st.res.stages.map((s, k) => `<button data-s="${s.i}" aria-pressed="${st.mode === 'map' && s.i === st.stage}"><span>${s.i} ${same !== false && G().nodes[s.i] ? esc(short(G().nodes[s.i].module)) : ''}</span>${v[k] === null ? `<span class="dim">${s.copy ? 'copy of the block before' : 'too small to measure'}</span><span></span>` : `<div><i class="${v[k] < 1.5 ? 'weak' : ''}" style="width:${v[k] / mx * 100}%"></i><u style="left:${100 / mx}%"></u></div><span class="num">${v[k].toFixed(1)}×</span>`}</button>`).join('')}</div>`;
      }
      o += remedies(scale, fin);
    } else o += `<p class="dim">${st.fromFile ? 'The label file is empty, so this board has no defects.' : 'Add the YOLO .txt file to see each defect.'}</p>`;
    if (j?.extra.length) o += L.length ? `<h3>False alarms</h3>${j.extra.slice(0, 20).map(d => `<p class="small">${pill('extra', d.twice ? 'Double' : 'No defect')} ${esc(cname(d.cls))}, confidence ${d.conf.toFixed(2)}</p>`).join('')}` : `<h3>Detections</h3>${j.extra.slice(0, 20).map((d, k) => `<p class="small">${pill('found', String(k + 1))} ${esc(cname(d.cls))}, confidence ${d.conf.toFixed(2)}</p>`).join('')}`;
    o += `<h3>Limits</h3><div class="f"><label for="conf">Confidence</label><input id="conf" inputmode="decimal" value="${st.conf}"></div><div class="f"><label for="iou">IoU needed to count as found</label><input id="iou" inputmode="decimal" value="${st.iou}"></div><div class="f"><label for="clear">Clear from<small>cells across the short side</small></label><input id="clear" inputmode="decimal" value="${st.clear}"></div><div class="f"><label for="lost">Lost below<small>cells</small></label><input id="lost" inputmode="decimal" value="${st.lost}"></div>
    <div class="f"><label for="cnames">Class names<small>In label order, with commas</small></label><input id="cnames" value="${esc(Array.from(st.names, n => n ?? '').join(', '))}"></div>
    <h3>A whole dataset</h3><p class="dim small">Choose all your label .txt files to see how many defects each scale can hold. It assumes every image is ${W} × ${H} px.</p><div class="row"><button data-i="many">Add many label files</button><input type="file" id="imany" multiple accept=".txt" hidden></div>${dataset(scale)}`;
    return o;
  }
  const tally = (list, fn) => { const c = { clear: 0, risk: 0, lost: 0 }; list.forEach(l => c[fn(l)]++); return `<td class="n">${c.clear}</td><td class="n">${c.risk}</td><td class="n">${c.lost}</td>`; };
  function remedies(scale, fin) {
    const { W, H } = st.img, g = G(), L = st.labels, now = ev.gflops, [iw] = netSize(), e2 = B.evaluate(g, iw * 2), t = V.tiles(W, H, iw), rows = [['As it is', fin, scale, B.evaluate(g, iw).gflops], [`Input ${iw * 2}`, fin, V.fit(W, H, iw * 2).r, e2.gflops]];
    if (t > 1) rows.push([`${t} tiles of ${iw}`, fin, 1, now * t]); let p; try { p = B.evaluate(B.finerHead(g).graph, iw); } catch { } if (p?.ok && fin > 4) rows.push([`Add P${Math.log2(p.strides[0])} output`, p.strides[0], scale, p.gflops]);
    return `<h3>What would keep them visible</h3><table><tr><th>Option</th><th>Clear</th><th>At-Risk</th><th>Lost</th><th>GFLOPs</th></tr>${rows.map(([n, s, r, c]) => `<tr><td>${n}</td>${tally(L, l => stat(l, s, r))}<td class="n">${c.toFixed(1)}</td></tr>`).join('')}</table><p class="dim small">Size heuristic only. A reviewer may ask why you changed the network instead of the input, so compare all of these. Tiles overlap by 20%.</p>`;
  }
  function dataset(scale) { if (!st.sizes) return ''; const { W, H } = st.img, L = st.sizes.list.map(l => V.toPixels(l, W, H)); return `<table><tr><th>${N(L.length)} defects</th><th>Clear</th><th>At-Risk</th><th>Lost</th></tr>${V.LEVELS.map(s => `<tr><td>P${Math.log2(s)}${ev.strides.includes(s) ? ', output' : ''}</td>${tally(L, l => stat(l, s, scale))}</tr>`).join('')}</table>`; }
  function after() {
    bins(); closeup();
    if (!st.img || !st.labels[st.sel]) return; const l = st.labels[st.sel], f = input().fit, cx = (l.x0 + l.x1) / 2, cy = (l.y0 + l.y1) / 2, side = Math.max(l.x1 - l.x0, l.y1 - l.y0) * 2.6;
    document.querySelectorAll('[data-crop]').forEach(c => { const k = c.dataset.crop, x = c.getContext('2d'); let src = st.img.canvas, sx = cx - side / 2, sy = cy - side / 2, sw = side; if (k !== 'photo') { const s = k === 'in' ? 1 : +k; src = k === 'in' ? inputPic : average(s); sx = (sx * f.r + f.left) / s; sy = (sy * f.r + f.top) / s; sw = side * f.r / s; } x.imageSmoothingEnabled = k === 'photo'; x.drawImage(src, sx, sy, sw, sw, 0, 0, 120, 120); const q = 120 / side; x.strokeStyle = '#fff'; x.lineWidth = 1.5; x.strokeRect((l.x0 - cx + side / 2) * q, (l.y0 - cy + side / 2) * q, (l.x1 - l.x0) * q, (l.y1 - l.y0) * q); });
  }
  const goStage = i => { const all = st.res?.stages.length ? st.res.stages.map(s => s.i) : null; st.stage = Math.min(stageCount() - 1, Math.max(0, i)); if (all && !all.includes(st.stage)) st.stage = all.reduce((a, b) => Math.abs(b - i) < Math.abs(a - i) ? b : a); if (st.mode === 'map') loadMap(); draw(); panel(); };
  function click(d) {
    if (d.pg) { st.page = d.pg; draw(); return panel(); }
    if (d.d !== undefined) return pick(+d.d); if (d.s !== undefined) { st.mode = 'map'; return goStage(+d.s); }
    if (d.m) { st.mode = d.m; if (d.m !== 'photo' && st.stage >= stageCount()) st.stage = 0; if (d.m === 'map') loadMap(); draw(); return panel(); }
    ({ ...setActions, files: () => $('ifiles').click(), model: () => $('imodel').click(), many: () => $('imany').click(), trymodel: practiceModel, practice: () => { practice(); draw(); panel(); say('Practice board'); if (st.model) run(); }, prev: () => goStage(st.stage - 1), next: () => goStage(st.stage + 1) })[d.i]?.();
  }
  function change(t) {
    if (t.type === 'file') return t.id === 'iref' ? refFile(t.files[0]) : t.id === 'iset' ? setFiles(t.files, true) : /^(ires|idir)$/.test(t.id) ? setFiles(t.files, false) : files(t.files);
    if (t.id === 'gsel') { T.sel = t.value; draw(); return panel(); }
    if (t.id === 'tconf') { const v = Number(t.value); if (!(v >= .001 && v < 1)) { say('Use a number between 0 and 1.', true); return panel(); } T.conf = v; T.runs.forEach(r => { if (r.res) scoreRun(r); }); draw(); return panel(); } if (t.id === 'stagepos') return goStage(+t.value);
    if (t.id === 'chan') { st.channel = t.value; loadMap(); return panel(); }
    if (t.id === 'cnames') { st.names = t.value.split(',').map(s => s.trim()); draw(); return panel(); }
    const v = Number(t.value), ok = { conf: v >= .001 && v < 1, iou: v > 0 && v < 1, clear: v >= st.lost, lost: v > 0 && v <= st.clear }[t.id];
    if (ok === undefined) return; if (!ok || t.value.trim() === '') { say(t.id === 'conf' || t.id === 'iou' ? 'Use a number between 0 and 1.' : 'Clear must be at least as large as Lost.', true); return panel(); }
    st[t.id] = v; if (st.res) judge(); draw(); panel();
  }
  /* --- used by the other views --- */
  const reference = () => { const l = st.img && st.labels[st.sel]; if (!l) return { px: 14, name: 'A 14 px defect' }; const [iw, ih] = [S.img, S.img], f = V.fit(st.img.W, st.img.H, iw, ih); return { px: Math.min(l.x1 - l.x0, l.y1 - l.y0) * f.r, name: `Defect ${st.sel + 1}` }; };
  /* Sizes at the network input and class counts: from the label files if there are many, else from the open image. */
  function stats() { if (!st.img) return null; const { W, H } = st.img, f = V.fit(W, H, S.img).r, L = st.sizes ? st.sizes.list.map(l => V.toPixels(l, W, H)) : st.labels; if (!L.length) return null; const classes = {}; L.forEach(l => { classes[l.cls] = (classes[l.cls] || 0) + 1; }); return { n: L.length, max: Math.max(...L.map(l => Math.max(l.x1 - l.x0, l.y1 - l.y0))) * f, classes }; }
  const hasMaps = () => !!st.res?.stages.length && sameNetwork() !== false;
  /* The numbers that go into and come out of a block, at the centre of the selected defect (or of the photo). */
  async function values(block, froms, paths) { const l = st.labels[st.sel], f = input().fit, x = l ? (l.x0 + l.x1) / 2 : st.img.W / 2, y = l ? (l.y0 + l.y1) / 2 : st.img.H / 2, m = await call('values', { block, froms, paths, fx: (x * f.r + f.left) / f.iw, fy: (y * f.r + f.top) / f.ih }); return { at: m.at, point: { x, y, label: l ? `the centre of defect ${st.sel + 1}` : 'the centre of the photo' } }; }
  function tallyFor(g) { if (!st.img || !st.labels.length) return null; const e = B.evaluate(g, S.img); if (!e.strides.length) return null; const s = Math.min(...e.strides), f = V.fit(st.img.W, st.img.H, S.img), c = { clear: 0, risk: 0, lost: 0 }; st.labels.forEach(l => c[stat(l, s, f.r)]++); return Object.values(c); }
  async function allMaps() { if (!st.res || st.res.canv) return; const c = {}, res = st.res; try { for (const s of res.stages) c[s.i] = tint(await call('map', { block: s.i, channel: null })); res.canv = c; } catch (e) { say(e.message, true); } }
  function face(i, mode) { open(); if (mode === 'map') return hasMaps() ? st.res.canv?.[i] : null; const s = ev.nodes[G().nodes[i].id].stride; return Number.isInteger(s) ? average(Math.round(s * netSize()[0] / S.img)) : null; }
  async function bins() { const l = st.judged?.labels[st.sel], d = l && l.det !== null && st.judged.dets[l.det], res = st.res; if (!d || d.i === undefined || !st.model.info.dfl || res.bins?.[d.i]) return; try { const m = await call('bins', { anchor: d.i }); (res.bins ||= {})[d.i] = m.bins; if (res === st.res) panel(); } catch { } }
  function anchorOf(i) { const [iw, ih] = netSize(), n = st.res.raw.n; for (const S0 of [[8, 16, 32], [4, 8, 16, 32], [8, 16], [4, 8, 16], [8, 16, 32, 64], [4, 8]]) { const c = S0.map(s => (iw / s) * (ih / s)); if (c.reduce((a, b) => a + b) !== n) continue; let k = i; for (let j = 0; j < c.length; j++) { if (k < c[j]) return { s: S0[j], x: (k % (iw / S0[j]) + .5) * S0[j], y: (Math.floor(k / (iw / S0[j])) + .5) * S0[j] }; k -= c[j]; } } return null; }
  function binsHTML() {
    const l = st.judged?.labels[st.sel], d = l && l.det !== null && st.judged.dets[l.det], b = d && st.res.bins?.[d.i], a = d && d.i !== undefined && anchorOf(d.i); if (!b || !a) return ''; const mean = q => q.reduce((s, v, k) => s + v * k, 0), sharp = q => Math.max(...q.map((v, k) => v + (q[k + 1] || 0)));
    return `<h3>How sharp is each edge of its box?</h3><p class="dim small">Real output of your model from P${Math.log2(a.s)}, where one bin is ${a.s} px of the input. Each edge is a spread over ${b[0].length} distances (DFL). One tall bar, or two side by side, is a sharp edge. A wide spread means the model is unsure where the edge is. Sharp does not mean correct.</p><div class="bins">${['Left', 'Top', 'Right', 'Bottom'].map((t, k) => { const m = Math.max(...b[k]); return `<span>${t}</span><div role="img" aria-label="${t} edge, ${mean(b[k]).toFixed(1)} bins">${b[k].map(v => `<i style="height:${v / m * 100}%"></i>`).join('')}</div><span class="num">${(mean(b[k]) * a.s).toFixed(1)} px<br>${Math.round(sharp(b[k]) * 100)}% in 2 bins</span>`; }).join('')}</div>`;
  }
/*SET*/
  return { input, pic: () => (input(), inputPic), call, sameNetwork, reference, stats, hasMaps, values, reportData, addResults: list => setFiles(list, false), tally: tallyFor, allMaps, face, bins, anchorOf, open, draw, panel: panelHTML, after, click, change, files, st };
})();
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => { e.preventDefault(); if (e.dataTransfer?.files.length) { if (S.view !== 'photo') setView('photo'); I.files(e.dataTransfer.files); } });
