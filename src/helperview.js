/* ---------- the Python helper: PyTorch and Ultralytics on your own machine ----------
   bench_server.py serves this page and an API at /api. Every request carries the token from the address. Without the
   helper YOLOscope works as before. */
const H = { ok: false, info: null, token: '', real: null, key: '', busy: false, again: false, jobs: {}, form: { which: 'this', data: '', seeds: '0 1 2', test: 'last', imagenet: true }, spec: '', cls: '' };
async function api(path, body, raw) {
  const r = await fetch(path, { method: body === undefined ? 'GET' : 'POST', headers: { 'X-Bench-Token': H.token, ...(raw ? { 'X-Name': raw } : { 'Content-Type': 'application/json' }) }, body: body === undefined ? undefined : raw ? body : JSON.stringify(body) });
  const kind = r.headers.get('Content-Type') || ''; if (!kind.includes('json')) { if (!r.ok) throw new Error(`the helper answered ${r.status}`); return r.arrayBuffer(); }
  const j = await r.json(); if (!r.ok || j.ok === false) throw new Error(j.error || `the helper answered ${r.status}`); return j;
}
async function helperStart() {
  if (!/^https?:$/.test(location.protocol)) return; const m = /token=([\w-]+)/.exec(location.hash); let t = m ? m[1] : ''; try { t ||= sessionStorage.getItem('bench-token') || ''; } catch { }
  if (!t) return; H.token = t;
  try { H.info = await api('/api/hello'); H.ok = true; try { sessionStorage.setItem('bench-token', t); } catch { } if (m) history.replaceState(null, '', location.pathname + location.search);
    let ids = []; try { ids = JSON.parse(sessionStorage.getItem('bench-jobs') || '[]'); } catch { } ids.filter(id => H.info.jobs.includes(id)).forEach(id => { H.jobs[id] ||= { id, added: {}, finished: false }; });
    helperChip(); checkSoon(); if (Object.keys(H.jobs).length) pollJobs(); if (S.tab === 'files' || S.tab === 'model') panel();
  } catch (e) { H.ok = false; H.error = e.message; helperChip(); }
}
const keyOf = g => B.canonical(g) + '|' + S.img + '|' + JSON.stringify(B.ownModules(g)) + '|' + JSON.stringify(B.usedBackbones(g).map(b => b.name));
const helperNow = () => H.real && ev.ok && H.real.key === keyOf(G()) ? H.real : null;
const helperName = () => `Ultralytics ${H.info.ultralytics}${H.info.device && H.info.device !== 'CPU' ? `, ${H.info.device}` : ', CPU'}`;
function helperChip() {
  const el = $('m-h'); if (!el) return; if (!H.token) { el.hidden = true; return; } el.hidden = false;
  if (!H.ok) { el.className = 'bad'; el.textContent = 'Python helper not reached'; el.title = H.error || ''; return; }
  const r = helperNow(); let t = `Python: ${helperName()}`, c = 'dim';
  if (H.busy || (ev.ok && !r)) t += ', checking…';
  else if (!ev.ok) t += ', waiting for a network without errors';
  else if (r.error) { t += ' cannot build it'; c = 'bad'; }
  else { t += r.diff.length ? `, differs at block ${r.diff[0].i}` : ', same numbers'; c = r.diff.length ? 'bad' : 'ok'; }
  el.className = c; el.textContent = t; el.title = r?.error || (r?.diff || []).map(d => d.text).join('\n');
}
function packFiles(g, loose = false) {
  const v = { id: 'v0', key: 'manual', name: g.name, file: B.fileName(g).replace('.yaml', ''), factor: '', hypothesis: '', graph: g };
  return { files: Object.fromEntries(Ledger.pack([v], S.led.settings, PY(), loose)), yaml: `models/${v.file}.yaml` };
}
let checkTimer = 0;
function checkSoon() { if (!H.ok) return; clearTimeout(checkTimer); checkTimer = setTimeout(check, 600); }
async function check() {
  if (!H.ok) return; if (!ev.ok) { H.real = null; H.key = ''; helperChip(); return; }
  const g = G(), key = keyOf(g);
  if (key === H.key && H.real?.key === key) return; if (H.busy) { H.again = true; return; }
  H.key = key; H.busy = true; helperChip(); const e = ev;
  try { const p = packFiles(g), r = await api('/api/build', { ...p, imgsz: S.img }); H.real = { key, ...r, diff: compare(g, e, r) }; }
  catch (x) { H.real = { key, error: x.message, diff: [] }; }
  H.busy = false; meter(); if (S.tab === 'block' && !$('panel').contains(document.activeElement)) panel(); if (H.again) { H.again = false; check(); }
}
function compare(g, e, r) {
  const out = []; g.nodes.forEach((n, i) => { const L = r.layers[i], x = e.nodes[n.id]; if (!L) return out.push({ i, text: `block ${i} is missing in Ultralytics` });
    if (!x.unknown && L.params !== x.params) out.push({ i, text: `block ${i}: ${N(L.params)} parameters in Ultralytics, ${N(x.params)} in YOLOscope` });
    const want = Bench.isHead(n) ? null : x.maps || x.out; if (want && L.shape && JSON.stringify(L.shape) !== JSON.stringify(want)) out.push({ i, text: `block ${i}: output ${JSON.stringify(L.shape)} in Ultralytics, ${JSON.stringify(want)} in YOLOscope` }); });
  return out;
}
function helperBlockHTML(n) {
  const r = helperNow(); if (!H.ok || !r || r.error) return ''; const i = B.at(G(), n.id), L = r.layers[i]; if (!L) return '';
  const d = r.diff.filter(x => x.i === i), shape = Bench.isHead(n) ? '' : Array.isArray(L.shape?.[0]) ? L.shape.map(s => s.join(' × ')).join(', ') : (L.shape || []).join(' × ');
  return `<p class="small ${d.length ? 'bad' : 'dim'}">In ${esc(helperName())}: ${N(L.params)} parameters${shape ? `, output ${shape}` : ''}. ${d.length ? 'This differs from YOLOscope.' : 'The same as YOLOscope.'}</p>`;
}
function helperMeter() {
  const r = helperNow(); if (!H.ok || !r || r.error || r.gflops === null || r.gflops === undefined) return ''; const own = ev.unknown;
  return own || Math.abs(r.gflops / ev.gflops - 1) > .002 ? ` <span class="dim">(Ultralytics: ${N(r.params)} params, ${r.gflops.toFixed(2)} GFLOPs)</span>` : '';
}
/* --- best.pt in the Image tab --- */
async function toOnnx(buf, name) {
  if (!H.ok) throw new Error('A browser cannot open a .pt file. Start the Python helper (bench_server.py), or convert it once with: yolo export model=best.pt format=onnx');
  const up = await api('/api/upload', buf, name), g = ev.ok ? G() : B.baseline('yolov8'), r = await api('/api/export', { upload: up.upload, ...packFiles(g), imgsz: S.img });
  return api('/api/file/' + r.file);
}
window.BenchHelper = { ok: () => H.ok, toOnnx };
/* --- any CNN measured by the helper --- */
const helperProbeHTML = () => !H.ok ? '<p class="dim small">With the Python helper (bench_server.py) running, you can measure a network here, without the steps above.</p>' : `<p><b>Measure it with the Python helper</b></p><div class="row"><input id="bbspec" style="flex:1" placeholder="resnet34, or timm:regnety_016" value="${esc(H.spec)}" aria-label="Network name"><button data-act="bbmeasure">Measure</button></div><div class="row"><input id="bbcls" style="flex:1" placeholder="Class name in your file, such as MyNet" value="${esc(H.cls)}" aria-label="Class name"><button data-act="bbcode">Measure my .py file</button><input type="file" id="bbpy" accept=".py" hidden></div>`;
async function measure(req, label) {
  say(`Measuring ${label} in PyTorch. This can take a minute.`); try { const r = await api('/api/probe', req); addBackbone(JSON.stringify(r.backbone)); } catch (e) { say(`Not measured: ${e.message}`, true); }
}
/* --- training and testing on the helper --- */
const jobName = id => H.jobs[id]?.st?.name || id;
function trainHTML() {
  if (!H.token) return `<h3>Train and test with the Python helper</h3><p class="dim small">Start bench_server.py on your laptop or GPU pod and open the address it prints. Then this page can check every change in Ultralytics, open best.pt files, measure any CNN, and train and test networks. The steps are in HELPER.txt, in the laptop copy of YOLOscope (yolo-dissection-bench.zip).</p>`;
  if (!H.ok) return `<h3>Train and test with the Python helper</h3><div class="alert">The helper did not answer: ${esc(H.error || 'unknown reason')}. Is bench_server.py still running?</div>`;
  const f = H.form, L = S.led.variants.length, s = S.led.settings, outside = B.usedBackbones(G()).length || S.led.variants.some(v => B.usedBackbones(v.graph).length);
  let o = `<h3>Train and test with the Python helper</h3><p class="dim small">Connected: Python ${esc(H.info.python)}, torch ${esc(H.info.torch)}, ${esc(helperName())}${H.info.pycocotools ? '' : '. pycocotools is missing, so AP by size is left out'}.</p>
  <div class="f"><label for="hw">Networks</label><select id="hw"><option value="this">This network</option>${L ? `<option value="ledger"${f.which === 'ledger' ? ' selected' : ''}>Every network in the ledger (${L})</option>` : ''}</select></div>
  <div class="f"><label for="hdata">Dataset file<small>The data.yaml on the helper's computer, with its full path</small></label><input id="hdata" value="${esc(f.data)}" placeholder="/workspace/data/hripcb/data.yaml" spellcheck="false"></div><div class="row"><button data-act="hbrowse">Find the dataset file on the helper's computer</button></div>
  <div class="f"><label for="hseeds">Seeds</label><input id="hseeds" value="${esc(f.seeds)}"></div>
  <div class="f"><label for="htest">Test set<small>Predictions on the "test" split, or "val" if there is none</small></label><select id="htest"><option value="last"${f.test === 'last' ? ' selected' : ''}>from last.pt</option><option value="best"${f.test === 'best' ? ' selected' : ''}>from best.pt</option><option value=""${f.test === '' ? ' selected' : ''}>not needed</option></select></div>
  ${outside ? `<div class="f"><label for="himg">ImageNet weights for the outside backbone<small>Downloaded at the first run</small></label><input type="checkbox" id="himg"${f.imagenet ? ' checked' : ''}></div>` : ''}
  <p class="dim small">${s.epochs} epochs, image ${s.imgsz}, batch ${s.batch}, ${s.pretrained ? 'stock weights where they fit' : 'from scratch'}. Change these under Ablate, Ledger, for every network at once.</p>
  <div class="row"><button class="go" data-act="htrain" style="flex:1"${f.which === 'this' && !ev.ok ? ' disabled' : ''}>Start training</button></div>`;
  for (const [id, j] of Object.entries(H.jobs).reverse()) { const st = j.st; if (!st) { o += `<p class="dim small">${esc(id)}: waiting for the first answer</p>`; continue; }
    const runs = Object.keys(st.runs).length, ep = Object.values(st.runs).map(t => t.trim().split('\n').length - 1);
    o += `<div class="job"><p><b>${esc(st.name || id)}</b> <span class="${st.state === 'failed' ? 'bad' : 'dim'}">${{ running: 'training', done: 'finished', stopped: 'stopped', failed: 'failed' }[st.state]}, ${Math.floor(st.seconds / 60)} min</span></p><p class="dim small">${runs ? `${runs} run${runs > 1 ? 's' : ''} started, epochs done: ${ep.join(', ')}. ` : ''}${Object.keys(st.results).length} finished. The curves appear on the Image tab, Test set page${j.finished && st.tests.length ? ', with the test scores' : ''}.</p><details><summary>Last lines of the log</summary><pre class="num small" style="white-space:pre-wrap;max-height:240px;overflow:auto">${esc(st.log.slice(-20).join('\n'))}</pre></details>${st.state === 'running' ? `<div class="row"><button class="danger" data-act="hstop" data-job="${esc(id)}">Stop</button></div>` : ''}</div>`; }
  return o;
}
async function startTraining() {
  const f = H.form, data = f.data.trim(), seeds = f.seeds.split(/[\s,]+/).filter(Boolean).map(Number);
  if (!data) return say('Write the path of the data.yaml on the helper\'s computer.', true); if (!seeds.length || seeds.some(s => !Number.isInteger(s) || s < 0)) return say('Seeds must be whole numbers, such as 0 1 2.', true);
  let list; if (f.which === 'ledger') list = S.led.variants; else { const g = G(); list = [{ id: 'v0', key: 'manual', name: g.name, file: B.fileName(g).replace('.yaml', ''), factor: '', hypothesis: '', graph: g }]; }
  try { const files = Object.fromEntries(Ledger.pack(list, S.led.settings, PY())), r = await api('/api/train', { files, data, seeds, test: f.test, pretrained_backbone: f.imagenet, name: f.which === 'ledger' ? `Ledger, ${list.length} networks` : G().name });
    H.jobs[r.job] = { id: r.job, added: {}, finished: false }; try { sessionStorage.setItem('bench-jobs', JSON.stringify(Object.keys(H.jobs))); } catch { } say('Training started on the helper'); panel(); pollJobs();
  } catch (e) { say(`Not started: ${e.message}`, true); }
}
let polling = false;
async function pollJobs() {
  if (polling) return; polling = true;
  while (Object.values(H.jobs).some(j => !j.finished)) {
    for (const j of Object.values(H.jobs).filter(j => !j.finished)) {
      try { j.st = await api('/api/job/' + j.id); } catch (e) { j.finished = true; j.st = { state: 'failed', log: [e.message], runs: {}, results: {}, tests: [], seconds: 0, name: j.id }; continue; }
      const run = k => k.replace(/-seed(\d+)$/, '_s$1'), fresh = Object.entries(j.st.runs).filter(([k, t]) => j.added[k] !== t.length && t.trim().split('\n').length > 1);
      if (fresh.length) { fresh.forEach(([k, t]) => { j.added[k] = t.length; }); await I.addResults(fresh.map(([k, t]) => new File([t], run(k) + '.csv'))); }
      if (j.st.state !== 'running') {
        j.finished = true; let led = 0; for (const [k, r] of Object.entries(j.st.results)) { try { Ledger.readResult(S.led, JSON.stringify(r), k + '.json'); led++; } catch { } }
        const files = []; for (const name of j.st.tests) { try { const b = await api(`/api/job/${j.id}/file?name=${encodeURIComponent(name)}`); files.push(new File([b], name === 'test-truth.json' ? name : run(name.replace(/-test\.json$/, '')) + '.json')); } catch { } }
        if (files.length) await I.addResults(files.sort((a, b) => (b.name === 'test-truth.json') - (a.name === 'test-truth.json')));
        say(j.st.state === 'done' ? `Training finished${led ? `: results of ${led} run${led > 1 ? 's' : ''} are in the ledger` : ''}${files.length ? ', and the test scores are on the Test set page' : ''}` : `Training ${j.st.state}. See the log in the Files tab.`, j.st.state !== 'done'); store();
      }
    }
    if (S.tab === 'files' && !$('panel').contains(document.activeElement)) panel();
    await new Promise(ok => setTimeout(ok, 4000));
  }
  polling = false; if (S.tab === 'files') panel();
}
/* --- files on the helper's computer, in place of the laptop's file chooser ---
   Every "Add" button of YOLOscope opens a file input. With the helper connected, that opens this list instead. The chosen
   files are read from the helper and handed to the same code as files from the laptop. */
const nativeClick = HTMLInputElement.prototype.click;
HTMLInputElement.prototype.click = function () { if (this.type === 'file' && H.ok && H.info?.roots?.length) return podPick({ input: this }); return nativeClick.call(this); };
const P = { path: '', sel: new Set(), list: null, busy: false };
try { P.path = sessionStorage.getItem('bench-podpath') || ''; } catch { }
const IMG = ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tif', 'tiff'];
const extsOf = accept => { const out = new Set(); String(accept || '').split(',').map(s => s.trim().toLowerCase()).forEach(a => { if (a === 'image/*') IMG.forEach(e => out.add(e)); else if (a.startsWith('.')) out.add(a.slice(1)); }); return out; };
const sizeOf = b => b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} kB`;
function podPick(o) {
  P.o = o; P.exts = extsOf(o.accept ?? o.input?.accept); P.folder = !!o.input?.webkitdirectory; P.many = o.input ? o.input.multiple || P.folder : false; P.sel = new Set();
  let d = $('pod'); if (!d) { d = document.createElement('dialog'); d.id = 'pod'; document.body.append(d); d.addEventListener('click', podClick); d.addEventListener('change', e => { const t = e.target; if (t.dataset.f !== undefined) { t.checked ? P.sel.add(t.dataset.f) : P.sel.delete(t.dataset.f); podFoot(); } }); d.addEventListener('close', () => { P.busy = false; }); }
  d.showModal(); podGo(P.path);
}
async function podGo(path) {
  const d = $('pod'); d.innerHTML = '<p class="dim">Reading the folder…</p>'; P.sel = new Set();
  try { P.list = await api('/api/ls?path=' + encodeURIComponent(path)); P.path = P.list.path; try { sessionStorage.setItem('bench-podpath', P.path); } catch { } }
  catch (e) { if (path) return podGo(''); d.innerHTML = `<p class="bad">${esc(e.message)}</p><div class="row"><button data-p="cancel">Close</button></div>`; return; }
  podDraw();
}
function podDraw() {
  const L = P.list, shown = L.files.filter(f => !P.exts.size || P.exts.has(f.name.split('.').pop().toLowerCase())), hidden = L.files.length - shown.length, what = P.o.pathOnly ? 'Choose the file' : P.folder ? 'Choose a folder' : `Choose ${P.many ? 'files' : 'a file'}`;
  $('pod').innerHTML = `<h3 style="margin-top:0">${what} on the helper's computer</h3><p class="num small" style="overflow-wrap:anywhere">${esc(L.path || 'Shared folders')}</p>
  <div class="podlist">${L.parent !== null && L.parent !== undefined && !L.roots ? `<button class="podrow" data-go="${esc(L.parent)}">⬑ Up</button>` : ''}${L.dirs.map(n => `<button class="podrow" data-go="${esc(L.roots ? n : L.path.replace(/\/$/, '') + '/' + n)}">📁 ${esc(n)}</button>`).join('')}
  ${P.folder ? '' : shown.map(f => P.o.pathOnly || !P.many ? `<button class="podrow" data-one="${esc(f.name)}">${esc(f.name)} <span class="dim">${sizeOf(f.size)}</span></button>` : `<label class="podrow"><input type="checkbox" data-f="${esc(f.name)}"> ${esc(f.name)} <span class="dim">${sizeOf(f.size)}</span></label>`).join('')}
  ${!L.dirs.length && !shown.length ? '<p class="dim small">Nothing to choose here.</p>' : ''}</div>${hidden && !P.folder ? `<p class="dim small">${hidden} other file${hidden > 1 ? 's are' : ' is'} not shown, because this button does not read ${hidden > 1 ? 'them' : 'it'}.</p>` : ''}<div id="podfoot"></div>`;
  podFoot();
}
function podFoot() {
  const L = P.list, f = $('podfoot'); if (!f) return; const n = P.sel.size, here = L && !L.roots;
  f.innerHTML = `<div class="row" style="flex-wrap:wrap">${P.many && !P.folder ? `<button data-p="all">Select all shown</button><button class="go" data-p="add"${n ? '' : ' disabled'}>Add ${n || ''} selected</button>` : ''}${P.many && here ? `<button${P.folder ? ' class="go"' : ''} data-p="tree">${P.folder ? 'Use this folder' : 'Add everything in this folder and below'}</button>` : ''}</div><div class="row">${P.o.input ? '<button data-p="local">From this laptop instead</button>' : ''}<button data-p="cancel">Cancel</button></div>`;
}
async function podClick(e) {
  const b = e.target.closest('button'); if (!b || P.busy) return; const d = b.dataset, L = P.list;
  if (d.go !== undefined) return podGo(d.go);
  if (d.p === 'cancel') return $('pod').close();
  if (d.p === 'local') { $('pod').close(); return nativeClick.call(P.o.input); }
  if (d.p === 'all') { $('pod').querySelectorAll('[data-f]').forEach(c => { c.checked = true; P.sel.add(c.dataset.f); }); return podFoot(); }
  if (d.one !== undefined) { const path = L.path.replace(/\/$/, '') + '/' + d.one; if (P.o.pathOnly) { $('pod').close(); return P.o.done(path); } return podFetch([{ path, name: d.one, size: L.files.find(x => x.name === d.one)?.size || 0 }]); }
  if (d.p === 'add') return podFetch([...P.sel].map(n => ({ path: L.path.replace(/\/$/, '') + '/' + n, name: n, size: L.files.find(x => x.name === n)?.size || 0 })));
  if (d.p === 'tree') { P.busy = true; b.textContent = 'Looking through the folders…'; try { const w = await api(`/api/walk?path=${encodeURIComponent(L.path)}&ext=${[...P.exts].join(',')}`), top = L.path.split('/').filter(Boolean).pop() || 'folder'; P.busy = false; if (!w.files.length) { say('Nothing that this button reads is in that folder.', true); return podFoot(); } podFetch(w.files.map(f => ({ path: L.path.replace(/\/$/, '') + '/' + f.rel, name: f.rel.split('/').pop(), rel: top + '/' + f.rel, size: f.size }))); } catch (x) { P.busy = false; say(x.message, true); podFoot(); } }
}
async function podFetch(list) {
  const total = list.reduce((s, f) => s + f.size, 0); if (total > 1.5e9) return say(`That is ${sizeOf(total)}. Choose fewer files: the browser holds everything in memory.`, true);
  const input = P.o.input; $('pod').close(); const out = new Array(list.length); let done = 0;
  const type = n => { const e = n.split('.').pop().toLowerCase(); return IMG.includes(e) ? `image/${e === 'jpg' ? 'jpeg' : e === 'tif' ? 'tiff' : e}` : ''; };
  const one = async k => { const f = list[k], b = await api('/api/read?path=' + encodeURIComponent(f.path)), file = new File([b], f.name, { type: type(f.name) }); if (f.rel) Object.defineProperty(file, 'webkitRelativePath', { value: f.rel }); out[k] = file; done++; if (list.length > 3) say(`Reading ${done} of ${list.length} files from the helper (${sizeOf(total)})`); };
  try { let next = 0; await Promise.all(Array.from({ length: Math.min(6, list.length) }, async () => { while (next < list.length) await one(next++); })); }
  catch (e) { return say(`Not read: ${e.message}`, true); }
  Object.defineProperty(input, 'files', { value: out, configurable: true }); input.dispatchEvent(new Event('change', { bubbles: true })); setTimeout(() => { delete input.files; }, 0);
}

/* ---------- any model of Ultralytics, built and measured by the helper ---------- */
const U = { list: null, file: '', scale: '', busy: false, err: '', asked: false };
const UGROUPS = { v3: 'YOLOv3', v5: 'YOLOv5', v6: 'YOLOv6', v8: 'YOLOv8', v9: 'YOLOv9', v10: 'YOLOv10', '11': 'YOLO11', '12': 'YOLO12', '26': 'YOLO26', 'rt-detr': 'RT-DETR' };
const uOrder = g => { const k = Object.keys(UGROUPS).indexOf(g); return k < 0 ? 99 : k; };
function uTask(f) {
  const t = [[/-seg/, 'segmentation'], [/-pose/, 'pose'], [/-obb/, 'rotated boxes (OBB)'], [/-cls/, 'classification'], [/-depth/, 'depth'], [/-sem/, 'semantic segmentation'], [/world/, 'open vocabulary (World)'], [/^yoloe/, 'open vocabulary (YOLOE)'], [/rtdetr/, 'detection, transformer decoder']].find(([r]) => r.test(f));
  const extra = [[/-p2/, 'P2 output for small objects'], [/-p6/, 'P6 output for large images'], [/-ghost/, 'Ghost blocks'], [/resnet/, 'ResNet backbone'], [/-spp/, 'SPP'], [/-tiny/, 'tiny']].filter(([r]) => r.test(f)).map(x => x[1]);
  return [t ? t[1] : 'detection', ...extra].join(', ');
}
async function ultraList() {
  if (U.asked) return; U.asked = true;
  try { const r = await api('/api/models'); U.list = r.models; U.version = r.ultralytics; U.err = ''; } catch (e) { U.err = e.message; U.list = []; }
  if (S.tab === 'model') panel();
}
function ultraHTML() {
  let o = '<h3>Load from Ultralytics</h3>';
  if (!H.ok) return o + '<p class="dim small">With the Python helper connected, you can open any model that Ultralytics has: YOLOv3 to YOLO26 and RT-DETR, in their detection, segmentation, pose, OBB and classification versions.</p>';
  if ((H.info.helper || 1) < 2) return o + '<div class="alert">This needs the new helper. Replace bench_server.py, bench_worker.py and probe_backbone.py with the ones from the latest zip, then start the helper again.</div>';
  if (!U.list) { ultraList(); return o + `<p class="dim small">Reading the model files of Ultralytics ${esc(H.info.ultralytics)}…</p>`; }
  if (!U.list.length) return o + `<div class="alert">The helper could not list the model files of Ultralytics${U.err ? `: ${esc(U.err)}` : ''}.</div>`;
  const groups = [...new Set(U.list.map(m => m.group))].sort((a, b) => uOrder(a) - uOrder(b) || a.localeCompare(b));
  const m = U.list.find(x => x.file === U.file) || U.list.find(x => x.file === 'yolov9t.yaml') || U.list[0]; U.file = m.file;
  let scales = []; try { scales = Object.keys(B.parseYAML(m.text).scales || {}); } catch { }
  if (!scales.includes(U.scale)) U.scale = scales[0] || '';
  o += `<div class="f"><label for="ufile">Model file<small>${U.list.length} files in Ultralytics ${esc(U.version || H.info.ultralytics)}</small></label><select id="ufile">${groups.map(gr => `<optgroup label="${esc(UGROUPS[gr] || gr)}">${U.list.filter(x => x.group === gr).map(x => `<option value="${esc(x.file)}"${x.file === U.file ? ' selected' : ''}>${esc(x.file.replace(/\.yaml$/, ''))} · ${esc(uTask(x.file))}</option>`).join('')}</optgroup>`).join('')}</select></div>`;
  if (scales.length > 1) o += `<div class="f"><label for="uscale">Size</label><select id="uscale">${scales.map(k => `<option${k === U.scale ? ' selected' : ''}>${esc(k)}</option>`).join('')}</select></div>`;
  o += `<div class="row"><button data-act="uload"${U.busy ? ' disabled' : ''}>${U.busy ? 'Building it in Ultralytics…' : 'Load this model'}</button></div>`;
  if (U.err) o += `<div class="alert">${esc(U.err)}</div>`;
  return o + '<p class="dim small">The helper builds the model in Ultralytics. Blocks YOLOscope has formulas for are computed as usual. The others, such as RepNCSPELAN4, PSA or the Segment and Pose heads, are measured in PyTorch, with the layers inside them. This replaces the graph and clears the undo history.</p>';
}
/* The rows of a model file, the blocks among them that need measuring, and the pack that holds the file. */
function ultraPack(name, text) { const p = packFiles(G(), true); p.files[`models/${name}`] = text; return { files: p.files, yaml: `models/${name}` }; }
async function ultraLoad() {
  const m = U.list?.find(x => x.file === U.file); if (!m || U.busy) return;
  let d; try { d = B.parseYAML(m.text); } catch (e) { U.err = `The file could not be read: ${e.message}`; return panel(); }
  const rows = [...(d.backbone || []), ...(d.head || [])], trace = rows.map((r, i) => !B.M[r[2]] || B.M[r[2]].measured || i === rows.length - 1 ? i : -1).filter(i => i >= 0);
  U.busy = true; U.err = ''; panel(); say(`Building ${m.file}${U.scale ? ` at size ${U.scale}` : ''} in Ultralytics…`);
  try {
    const r = await api('/api/measure', { ...ultraPack(m.file, m.text), scale: U.scale, trace, imgsz: 640 });
    const { graph, warnings } = B.importYAML(m.text, { filename: m.file, scale: U.scale || undefined, measured: r });
    graph.name = m.file.replace(/\.yaml$/, '').replace(/^(yolo(?:v?\d+))(?=[-]|$)/, `$1${U.scale && U.scale.length === 1 ? U.scale : ''}`);
    U.busy = false; load(graph, graph, graph.name);
    const k = graph.nodes.filter(n => B.M[n.module].measured).length;
    say([`Loaded ${graph.name}: ${N(r.params)} parameters in Ultralytics${k ? `, ${k} block${k > 1 ? 's' : ''} measured in PyTorch` : ', every block computed by YOLOscope'}`, ...warnings].join('. '), !ev.ok);
  } catch (e) { U.busy = false; U.err = `Not loaded: ${e.message}`; panel(); say(U.err, true); }
}
async function remeasure() {
  if (!H.ok || U.busy) return; const g = G(), p = packFiles(g, true), trace = g.nodes.map((n, i) => B.M[n.module].measured ? i : -1).filter(i => i >= 0);
  U.busy = true; panel(); say('Measuring again in Ultralytics…');
  try { const r = await api('/api/measure', { ...p, scale: g.scale, trace, imgsz: 640 }); U.busy = false; apply('Measured again in Ultralytics', () => ({ graph: B.applyMeasure(G(), r) })); }
  catch (e) { U.busy = false; panel(); say(`Not measured: ${e.message}`, true); }
}
function measuredHTML(n, r) {
  const e = B.MEASURED[n.meas], stale = !e || r.errors.length, args = n.args.length ? `[${n.args.map(a => JSON.stringify(a)).join(', ')}]` : 'none';
  let o = `<p class="dim small">Arguments in the model file: <span class="num">${esc(args)}</span>${n.repeats > 1 ? `, repeated ${n.repeats} times before scaling` : ''}.</p>`;
  if (e) o += `<p class="dim small">YOLOscope has no formulas for ${esc(n.module)}, so these numbers were measured in PyTorch at ${e.imgsz} × ${e.imgsz}.${e.b ? ' "See what is inside" shows the layers recorded while it ran.' : e.why ? ` Its inner layers could not be recorded (${esc(e.why)}).` : ''} GFLOPs at other image sizes are scaled from that size.</p>`;
  if (stale) o += H.ok ? `<div class="row"><button data-act="remeasure"${U.busy ? ' disabled' : ''}>${U.busy ? 'Measuring…' : 'Measure again in Ultralytics'}</button></div>` : '<p class="dim small">Connect the Python helper to measure it again.</p>';
  return o;
}
