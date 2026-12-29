/* Ablation ledger: variants, measured results, coverage, exports. No DOM. */
const Ledger = (() => {
const METRICS = [['map50', 'mAP50'], ['map5095', 'mAP50-95'], ['ap_s', 'AP_S'], ['ap_m', 'AP_M'], ['ap_l', 'AP_L']], SIZE = ['ap_s', 'ap_m', 'ap_l'];
const fresh = () => ({ next: 1, sizeRef: 'original', limits: { params: 20, gflops: 15, pairs: 1e7 }, settings: { epochs: 100, imgsz: 640, batch: 16, pretrained: true, box: 7.5, cls: .5, dfl: 1.5 }, variants: [], own: {} });
const find = (L, id) => L.variants.find(v => v.id === id), baselineOf = L => L.variants.find(v => v.key === 'baseline'), proposedOf = L => L.variants.find(v => v.key === 'proposed');
function add(L, v) {
  if (!String(v.hypothesis || '').trim()) throw new Error('write one sentence on what you expect before you save a variant');
  const name = String(v.name || '').trim(); if (!name) throw new Error('give the variant a name'); if (L.variants.some(x => x.name.toLowerCase() === name.toLowerCase())) throw new Error(`a variant named "${name}" exists already`);
  const same = L.variants.find(x => Bench.canonical(x.graph) === Bench.canonical(v.graph)); if (same) throw new Error(`this network is already saved as "${same.name}"`);
  const x = { id: 'v' + L.next++, key: v.key || 'manual', name, parent: v.parent ?? null, design: v.design || null, factor: v.factor || '', hypothesis: v.hypothesis.trim(), graph: { ...Bench.clone(v.graph), name }, runs: {}, latency: null }; L.variants.push(x); return x;
}
/* Generated sets: the baseline and the removed-part variants all hang off the proposed network. */
function addSet(L, set) {
  let made = 0, skipped = 0; const old = proposedOf(L); if (old && !set.some(s => s.key === 'proposed' && Bench.canonical(s.graph) === Bench.canonical(old.graph))) throw new Error(`the ledger already has a proposed network ("${old.name}"). Delete it first, or start a new ledger`);
  for (const s of set) { try { add(L, { ...s, parent: null }); made++; } catch (e) { if (!/already saved|exists already/.test(e.message)) throw e; skipped++; } }
  const p = proposedOf(L), b = baselineOf(L); L.variants.forEach(v => { if (v.key !== 'baseline' && v.key !== 'manual' && v !== p && !v.parent) v.parent = p?.id ?? null; }); if (p && b) p.parent = b.id; return { made, skipped };
}
function remove(L, id) { const v = find(L, id); L.variants = L.variants.filter(x => x.id !== id); L.variants.forEach(x => { if (x.parent === id) x.parent = v.parent === x.id ? null : v.parent; }); }
/* What differs from the parent. Designs are compared setting by setting, other networks block by block. */
const FIELDS = { module: 'module', place: 'placement', levels: 'scales', direction: 'direction', pattern: 'attention', window: 'window', cross: 'cross-scale path', gate: 'gate' };
function difference(p, v) {
  if (!p) return { factors: [], blocks: null };
  const d = Bench.align(p.graph, v.graph), blocks = { added: d.added.length, removed: d.removed.length, changed: d.changed.length, rewired: d.rewired.length, settings: d.settings.length, detail: d }, A = p.design, B = v.design;
  if (p.key !== 'manual' && v.key !== 'manual' && (!A || !B)) return { factors: ['module'], blocks };
  if (A && B) { const own = B.module !== 'NeckFusion' || A.module !== 'NeckFusion'; return { factors: Object.keys(FIELDS).filter(k => !(own && ['pattern', 'window', 'cross', 'gate'].includes(k)) && !(k === 'direction' && own) && !(k === 'window' && (A.pattern !== 'window' || B.pattern !== 'window')) && JSON.stringify(A[k]) !== JSON.stringify(B[k])).map(k => FIELDS[k]), blocks }; }
  return { factors: null, blocks };
}
function values(v, m, ref) { return Object.values(v.runs).map(r => SIZE.includes(m) ? r[ref]?.[m] : r[m]).filter(x => typeof x === 'number'); }
function stat(a) { if (!a.length) return null; const mean = a.reduce((s, x) => s + x, 0) / a.length; return { n: a.length, mean, std: a.length > 1 ? Math.sqrt(a.reduce((s, x) => s + (x - mean) ** 2, 0) / (a.length - 1)) : null }; }
const metric = (L, v, m) => stat(values(v, m, L.sizeRef));
function setRun(v, seed, r) { if (!Number.isInteger(seed) || seed < 0) throw new Error('the seed must be a whole number from 0'); for (const [k, t] of METRICS) for (const o of SIZE.includes(k) ? [r.original, r.input] : [r]) if (o && o[k] != null && !(o[k] >= 0 && o[k] <= 1)) throw new Error(`${t} must be between 0 and 1, not ${o[k]}`); v.runs[seed] = r; }
function readResult(L, text, file) {
  let d; try { d = JSON.parse(text); } catch { throw new Error(`${file} is not valid JSON`); } if (d?.schema !== 'bench-result') throw new Error(`${file} is not a result file from train.py`);
  const v = find(L, d.variant), w = v && v.name === d.name ? v : L.variants.find(x => x.name === d.name); if (!w) throw new Error(`${file} belongs to "${d.name}", which is not in this ledger`);
  setRun(w, d.seed, { map50: d.map50, map5095: d.map5095, original: d.original || null, input: d.input || null, settings: { ...d.settings, pretrained: d.pretrained }, source: file }); return w;
}
/* Ultralytics results.csv: the epoch with the best mAP50-95, which is how Ultralytics chooses best.pt. */
function readCSV(text) {
  const rows = String(text).trim().split(/\r?\n/).map(l => l.split(',').map(s => s.trim())), h = rows.shift(), a = h.indexOf('metrics/mAP50(B)'), b = h.indexOf('metrics/mAP50-95(B)'), e = h.indexOf('epoch'); if (a < 0 || b < 0 || !rows.length) throw new Error('this CSV has no "metrics/mAP50(B)" and "metrics/mAP50-95(B)" columns');
  let k = -1; rows.forEach((r, i) => { if (Number.isFinite(+r[b]) && (k < 0 || +r[b] > +rows[k][b])) k = i; }); if (k < 0) throw new Error('this CSV has no finished epochs'); return { map50: +rows[k][a], map5095: +rows[k][b], epoch: +rows[k][e], epochs: rows.length };
}
const settingsKey = s => s ? JSON.stringify([...['epochs', 'imgsz', 'batch', 'pretrained'].map(k => s[k] ?? null), s.box ?? 7.5, s.cls ?? .5, s.dfl ?? 1.5]) : null;
/* Runs that were not trained the same way cannot be compared. */
function mixedSettings(L) { const k = new Set(L.variants.flatMap(v => Object.values(v.runs)).map(r => settingsKey(r.settings)).filter(Boolean)); return k.size > 1; }
/* Each line: what is needed, whether its networks exist, required or recommended, what is missing, and whether all of them have results. */
function coverage(L) {
  const ran = (...k) => k.every(x => L.variants.some(v => v.key === x && Object.keys(v.runs).length));
  const p = proposedOf(L), has = k => L.variants.some(v => v.key === k), d = p?.design, seeds = v => v ? Object.keys(v.runs).length : 0, out = [];
  out.push(['Module on and off', !!(p && baselineOf(L)), 'required', '', ran('baseline', 'proposed')]);
  if (!d || d.module === 'NeckFusion') { const parts = [...(d?.cross !== false && d?.direction !== 'none' ? [['no-cross', 'cross-scale path']] : []), ...(d?.pattern !== 'conv' ? [['no-attention', 'attention']] : []), ...(d?.gate !== false ? [['no-gate', 'gate']] : [])], miss = parts.filter(([k]) => !has(k)); out.push(['Each part removed on its own', !!p && !miss.length, 'required', miss.map(x => x[1]).join(', '), ran(...parts.map(x => x[0]))]); }
  const g = [['swap-se', 'SE', 'SEAttn'], ['swap-eca', 'ECA', 'ECAAttn'], ['swap-cbam', 'CBAM', 'CBAMAttn'], ['swap-ca', 'CA', 'CoordAttn']].filter(x => !has(x[0]) && d?.module !== x[2]); out.push(['SE, ECA, CBAM and CA in the same slots', !!p && !g.length, 'required', g.map(x => x[1]).join(', '), ran(...[['swap-se', 'SEAttn'], ['swap-eca', 'ECAAttn'], ['swap-cbam', 'CBAMAttn'], ['swap-ca', 'CoordAttn']].filter(x => x[1] !== d?.module).map(x => x[0]))]);
  const pl = ['backbone', 'neck', 'head'].filter(x => d?.place !== x && !has('place-' + x)); out.push(['Backbone, neck and head placement', !!p && !pl.length, 'required', pl.join(', '), ran(...['backbone', 'neck', 'head'].filter(x => x !== d?.place).map(x => 'place-' + x))]);
  out.push(['Which scales read each other', has('down') && has('up'), 'recommended', '', ran('down', 'up')]); out.push(['3 seeds for the baseline and the proposed network', seeds(p) >= 3 && seeds(baselineOf(L)) >= 3, 'required', `now ${seeds(baselineOf(L))} and ${seeds(p)}`, true]); return out;
}
const cost = (v, img = 640) => Bench.evaluate(v.graph, img);
function budget(L, v, img) { const b = baselineOf(L); if (!b) return null; const e = cost(v, img), f = cost(b, img), p = (e.params / f.params - 1) * 100, g = (e.gflops / f.gflops - 1) * 100; return { params: p, gflops: g, overParams: p > L.limits.params, overGflops: g > L.limits.gflops, unknown: !!e.unknown }; }
const fps = v => v.latency?.ms ? 1000 / v.latency.ms : null;
function table(L, img) { return L.variants.map(v => { const e = cost(v, img); return { v, params: e.params, gflops: e.gflops, unknown: !!e.unknown, m: Object.fromEntries(METRICS.map(([k]) => [k, metric(L, v, k)])), fps: fps(v), seeds: Object.keys(v.runs).length }; }); }
function csv(L, img) {
  const q = s => /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s, head = ['variant', 'changed', 'hypothesis', 'params', 'gflops', ...METRICS.flatMap(([k]) => [k, k + '_std']), 'seeds', 'size_reference', 'latency_ms', 'latency_std', 'fps', 'device', 'runtime', 'precision'];
  return [head.join(','), ...table(L, img).map(r => [r.v.name, r.v.factor, r.v.hypothesis, r.unknown ? '' : r.params, r.unknown ? '' : r.gflops.toFixed(4), ...METRICS.flatMap(([k]) => [r.m[k]?.mean ?? '', r.m[k]?.std ?? '']), r.seeds, L.sizeRef, r.v.latency?.ms ?? '', r.v.latency?.std ?? '', r.fps?.toFixed(2) ?? '', r.v.latency?.device ?? '', r.v.latency?.runtime ?? '', r.v.latency?.precision ?? ''].map(x => q(String(x))).join(','))].join('\n') + '\n';
}
function latex(L, img) {
  const t = s => String(s).replace(/([&%$#_{}])/g, '\\$1'), cell = s => s ? `${(s.mean * 100).toFixed(1)}${s.std !== null ? ` $\\pm$ ${(s.std * 100).toFixed(1)}` : ''}` : '--', few = L.variants.some(v => Object.keys(v.runs).length && Object.keys(v.runs).length < 3), dev = [...new Set(L.variants.map(v => v.latency && [v.latency.device, v.latency.runtime, v.latency.precision].filter(Boolean).join(', ')).filter(Boolean))];
  return `% Needs \\usepackage{booktabs}. Dashes are values that were not measured.${few ? '\n% Warning: some rows have fewer than 3 seeds.' : ''}${mixedSettings(L) ? '\n% Warning: the runs were not all trained with the same settings.' : ''}
\\begin{table}[t]
\\centering
\\caption{Ablation results. AP in \\%, mean $\\pm$ standard deviation over seeds. Object sizes measured in ${L.sizeRef === 'original' ? 'original image' : 'network input'} pixels.${dev.length ? ` Speed: ${t(dev.join('; '))}.` : ''}}
\\label{tab:ablation}
\\begin{tabular}{lrrrrrr}
\\toprule
Variant & Params (M) & GFLOPs & mAP$_{50}$ & mAP$_{50:95}$ & AP$_S$ & FPS \\\\
\\midrule
${table(L, img).map(r => `${t(r.v.name)} & ${r.unknown ? '--' : (r.params / 1e6).toFixed(2)} & ${r.unknown ? '--' : r.gflops.toFixed(1)} & ${cell(r.m.map50)} & ${cell(r.m.map5095)} & ${cell(r.m.ap_s)} & ${r.fps ? r.fps.toFixed(r.fps >= 30 ? 0 : 1) : '--'} \\\\`).join('\n')}
\\bottomrule
\\end{tabular}
\\end{table}
`;
}
/* Everything needed to train the variants outside YOLOscope. py = the Python files by name. */
function pack(list, settings, py, loose = false) {
  const used = new Set(), own = {}, out = []; list.forEach(v => Object.assign(own, Bench.ownModules(v.graph)));
  for (const v of list) { if (!loose && !Bench.evaluate(v.graph).ok) throw new Error(`"${v.name}" has errors. Fix it before you export`); /* Ultralytics reads the model size from names such as yolov8n, so a variant's own name must never look like one. */
    const safe = v.file || Bench.slug(v.name).replace(/yolo(e-)?v?\d+[nslmx]?-?/g, '').replace(/-+$/, '') || 'network'; let s = safe, k = 2; while (used.has(s)) s = safe.slice(0, 36) + '-' + k++; used.add(s); out.push([`models/${s}.yaml`, Bench.exportYAML(v.graph)], [`models/${s}.json`, JSON.stringify(Bench.modelInfo(v.graph, { id: v.id, key: v.key, changed: v.factor, hypothesis: v.hypothesis }), null, 1)]); }
  const names = Object.keys(own), future = new Set(), parts = [...new Set(names.map(n => own[n].code.replace(/^from __future__ import .*$/gm, l => { future.add(l.trim()); return ''; }).trim()))]; /* Python allows __future__ lines only at the top of a file */
  const code = names.length ? [...future].map(l => l + '\n').join('') + py['bench_modules.py'] + '\n\n# --- your own modules ---\n' + parts.join('\n\n\n') + '\n' : py['bench_modules.py'], rules = names.map(n => `"${n}": ("${own[n].gets || 'auto'}", ${own[n].out ? `lambda c, a: ${Bench.outPython(own[n].out)}` : 'None'}, "${own[n].size || 'same'}")`).join(', '), reg = py['register.py'].replace(/^NAMES = .*# BENCH_NAMES$/m, l => names.length ? l.replace(/\]/, names.map(n => `, "${n}"`).join('') + ']') : l).replace(/^RULES = .*# BENCH_RULES$/m, l => names.length ? `RULES = {${rules}}  # BENCH_RULES` : l);
  out.push(['bench_modules.py', code], ['register.py', reg], ...['verify.py', 'train.py', 'evaluate.py'].map(f => [f, py[f]]));
  const cnn = [...new Map(list.flatMap(v => Bench.usedBackbones(v.graph)).map(b => [Bench.backboneKey(b.kind, b.name), b])).values()];
  if (cnn.length) { for (const b of cnn) if (b.kind === 'file') out.push([`${b.name.split('.')[0]}.py`, b.code.endsWith('\n') ? b.code : b.code + '\n']);
    out.push(['probe_backbone.py', py['probe_backbone.py']], ['BACKBONE.txt', `Networks in models/ use an outside backbone: ${cnn.map(b => `${b.label} (${Bench.BACKBONE_KINDS[b.kind]})`).join(', ')}.

1. Packages. ${cnn.some(b => b.kind === 'timm') ? 'pip install timm. ' : ''}${cnn.some(b => b.kind === 'torchvision') ? 'torchvision comes with PyTorch. ' : ''}${cnn.some(b => b.kind === 'file') ? `Your own backbone is in ${cnn.filter(b => b.kind === 'file').map(b => b.name.split('.')[0] + '.py').join(', ')}, next to train.py. ` : ''}
2. Weights. ${cnn.some(b => b.kind !== 'file') ? `At the first run the ImageNet weights of the backbone are downloaded and kept in ~/.cache/torch/hub/checkpoints/. On a machine without internet, copy the weight file there first, or train from scratch:  BENCH_PRETRAINED=0 python train.py --data my_dataset.yaml` : 'A backbone from your own file starts from the weights that its class sets itself.'}
3. Check first. python verify.py builds every network without downloading weights and compares its sizes, parameters and GFLOPs with YOLOscope.
4. Always start training and testing from this folder, so that Python finds bench_modules.py${cnn.some(b => b.kind === 'file') ? ' and your backbone file' : ''} when it opens a saved model.
5. The neck and the head still take the stock YOLO weights where the shapes fit (pretrained: True in train_args.yaml). The first layers that read the new backbone start from random weights.
6. Ultralytics sets eps = 0.001 and momentum = 0.03 in every batch norm layer, also inside the outside backbone.
`]); }
  out.push(['train_args.yaml', `# The same for every variant. Change them here, never for one variant alone.\nepochs: ${settings.epochs}\nimgsz: ${settings.imgsz}\nbatch: ${settings.batch}\npretrained: ${settings.pretrained ? 'True' : 'False'} # stock weights, matched block by block so that inserted modules do not shift them\ndeterministic: True\nbox: ${settings.box ?? 7.5} # loss weights\ncls: ${settings.cls ?? .5}\ndfl: ${settings.dfl ?? 1.5}\n`]); return out;
}
/* Saved ledgers are read back with the same checks as saved networks. */
function load(d) {
  const L = fresh(); if (!d || typeof d !== 'object') return L; for (const k of ['params', 'gflops', 'pairs']) if (d.limits?.[k] > 0) L.limits[k] = +d.limits[k]; for (const k of ['epochs', 'imgsz', 'batch']) if (Number.isInteger(d.settings?.[k]) && d.settings[k] > 0) L.settings[k] = d.settings[k]; for (const k of ['box', 'cls', 'dfl']) if (Number.isFinite(d.settings?.[k]) && d.settings[k] >= 0) L.settings[k] = d.settings[k]; L.settings.pretrained = d.settings?.pretrained !== false; if (d.sizeRef === 'input') L.sizeRef = 'input';
  for (const [k, m] of Object.entries(d.own || {})) if (m && typeof m.code === 'string') { Bench.defineModule(k, m); L.own[k] = Bench.M[k].own; }
  for (const v of d.variants || []) { const g = Bench.loadProject({ schema: 'yolo-dissection-bench', version: 1, graph: v.graph }).graph; const x = { id: /^v\d+$/.test(v.id) ? v.id : 'v' + L.next, key: String(v.key || 'manual'), name: String(v.name), parent: typeof v.parent === 'string' ? v.parent : null, design: v.design && typeof v.design === 'object' ? v.design : null, factor: String(v.factor || ''), hypothesis: String(v.hypothesis || ''), graph: g, runs: {}, latency: v.latency?.ms > 0 ? v.latency : null }; for (const [s, r] of Object.entries(v.runs || {})) setRun(x, +s, r); L.variants.push(x); L.next = Math.max(L.next, +x.id.slice(1) + 1); }
  L.variants.forEach(v => { if (v.parent && !find(L, v.parent)) v.parent = null; }); return L;
}
return { METRICS, fresh, find, baselineOf, proposedOf, add, addSet, remove, difference, metric, stat, setRun, readResult, readCSV, mixedSettings, coverage, cost, budget, fps, table, csv, latex, pack, load };
})();
