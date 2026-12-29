/* Runs a trained ONNX model away from the page, so the page stays responsive. Nothing leaves the device. */
import * as ort from './ort.js';
let m_local = null; /* a downloaded copy cannot fetch its own files, so the page hands them over */
let session = null, info = null, last = null, keep = null, lastIn = null;
const say = (id, type, data = {}, move = []) => postMessage({ id, type, ...data }, move);

/* --- just enough of the ONNX file format to list the stages and expose them --- */
function* fields(b) {
  let p = 0; const varint = () => { let v = 0, m = 1, c; do { c = b[p++]; v += (c & 127) * m; m *= 128; } while (c & 128 && p < b.length); return v; };
  while (p < b.length) { const t = varint(), f = Math.floor(t / 8), w = t % 8; if (w === 0) yield [f, varint()]; else if (w === 2) { const n = varint(); if (p + n > b.length) throw new Error('cut off'); yield [f, b.subarray(p, p += n)]; } else if (w === 5) { p += 4; } else if (w === 1) { p += 8; } else throw new Error('format'); }
}
const text = b => new TextDecoder().decode(b);
const varints = b => { const o = []; let p = 0; while (p < b.length) { let v = 0, m = 1, c; do { c = b[p++]; v += (c & 127) * m; m *= 128; } while (c & 128 && p < b.length); o.push(v); } return o; };
const attrName = b => { for (const [f, v] of fields(b)) if (f === 1) return text(v); return ''; };
const attrValue = b => { let i = null; const ints = []; for (const [f, v] of fields(b)) { if (f === 3) i = v; else if (f === 8) typeof v === 'number' ? ints.push(v) : ints.push(...varints(v)); } return ints.length ? ints : i; };
/* the numbers of a weight tensor, as floats */
function floats(T) {
  if (!T) return null; if (T.type !== 1) throw new Error('The weights of this model are not 32-bit floats.');
  const src = T.raw || T.floats; if (!src) return null; const out = new Float32Array(src.length / 4); new Uint8Array(out.buffer).set(src); return out;
}
/* "m.0/m/m.0/cv1/conv/Conv" is the layer "m.0.m.0.cv1.conv" in PyTorch: the last part is the operation, and a list entry repeats the name of its list. */
const torchPath = rest => { const out = []; for (const s of rest.split('/').slice(0, -1)) { if (out.length && s.startsWith(out[out.length - 1] + '.')) out[out.length - 1] = s; else out.push(s); } return out.join('.'); };
function inspect(bytes) {
  const blocks = {}, inner = {}, meta = {}, inputs = [], outputs = [], made = {}, read = [], convs = {}, init = {}; let external = false, seen = false, dfl = '', order = 0;
  const value = b => { const o = { dims: [] }; for (const [f, v] of fields(b)) if (f === 1) o.name = text(v); else if (f === 2) for (const [g, t] of fields(v)) if (g === 1) for (const [h, s] of fields(t)) if (h === 1) o.type = s; else if (h === 2) for (const [i, d] of fields(s)) if (i === 1) { let n = 0; for (const [j, x] of fields(d)) if (j === 1) n = x; o.dims.push(n); } return o; };
  for (const [f, v] of fields(bytes)) {
    if (f === 14) { let k = '', x = ''; for (const [g, t] of fields(v)) g === 1 ? k = text(t) : g === 2 ? x = text(t) : 0; meta[k] = x; }
    if (f !== 7 || typeof v === 'number') continue; seen = true;
    for (const [g, t] of fields(v)) {
      if (g === 1) { let name = '', out = '', op = ''; const ins = [], outs = []; const attrs = {}; for (const [h, s] of fields(t)) if (h === 1) ins.push(text(s)); else if (h === 2) { outs.push(text(s)); out ||= outs[0]; } else if (h === 3) name = text(s); else if (h === 4) op = text(s); else if (h === 5 && typeof s !== 'number') attrs[attrName(s)] = attrValue(s); const m = /^\/model\.(\d+)\//.exec(name); const bi = m ? +m[1] : -1; outs.forEach(o => { made[o] = { b: bi, k: order }; }); order++; if (op !== 'Constant') read.push([bi, ins]); if (m && op === 'Conv') (convs[+m[1]] ||= []).push({ path: torchPath(name.slice(m[0].length)), x: ins[0], w: ins[1], b: ins[2], out, attrs }); if (m && op !== 'Constant') { blocks[+m[1]] = { out, op }; (inner[+m[1]] ||= []).push({ path: torchPath(name.slice(m[0].length)), out }); } if (op === 'Softmax' && /\/dfl\//.test(name)) dfl = out; }
      else if (g === 5) { const T = { dims: [] }; for (const [h, s] of fields(t)) { if (h === 14 && s === 1) external = true; else if (h === 1) typeof s === 'number' ? T.dims.push(s) : T.dims.push(...varints(s)); else if (h === 2) T.type = s; else if (h === 8) T.name = text(s); else if (h === 9) T.raw = s; else if (h === 4 && typeof s !== 'number') T.floats = s; } if (T.name) init[T.name] = T; }
      else if (g === 11) inputs.push(value(t)); else if (g === 12) outputs.push(value(t));
    }
  }
  /* A block without operations of its own only passes a map on, such as a Pick after an outside backbone. Its map is one
     that the block before it made and that later blocks read: the first such map for the first such block, and so on. */
  const cross = {}; for (const [bi, ins] of read) for (const t of ins) { const p = made[t]; if (p && p.b >= 0 && p.b !== bi) (cross[p.b] ||= new Map()).set(t, p.k); }
  const ids = Object.keys(blocks).map(Number).sort((a, b) => a - b), top = ids[ids.length - 1];
  for (const s of ids) { const gap = []; for (let k = s + 1; k < top && !(k in blocks); k++) gap.push(k); if (!gap.length) continue; const T = [...(cross[s] || [])].sort((a, b) => a[1] - b[1]).map(x => x[0]); if (T.length === gap.length) gap.forEach((k, q) => { blocks[k] = { out: T[q], op: 'Pass' }; }); }
  if (!seen) throw new Error('format'); return { blocks, inner, meta, inputs, outputs, external, dfl, convs, init };
}
/* Adding graph outputs: a second, partial graph message is merged into the first by the file format itself. */
function expose(bytes, names) {
  const enc = new TextEncoder(), vi = n => { const o = []; do { o.push(n % 128 + (n > 127 ? 128 : 0)); n = Math.floor(n / 128); } while (n); return o; }, wrap = (f, b) => [...vi(f * 8 + 2), ...vi(b.length), ...b];
  const tail = wrap(7, names.flatMap(n => wrap(12, wrap(1, [...enc.encode(n)])))), out = new Uint8Array(bytes.length + tail.length); out.set(bytes); out.set(tail, bytes.length); return out;
}
async function load(id, m) {
  const bytes = new Uint8Array(m.model); let x;
  if (bytes[0] === 0x50 && bytes[1] === 0x4B) throw new Error('This is a PyTorch .pt file. A browser cannot run it. Convert it once with: yolo export model=best.pt format=onnx');
  try { x = inspect(bytes); } catch { throw new Error('This file is not a readable ONNX model.'); }
  if (x.external) throw new Error('This ONNX file keeps its weights in a second file. Export it again so that everything is in one file.');
  const task = x.meta.task || 'detect'; if (!['detect', 'pose', 'segment'].includes(task)) throw new Error(`This model does "${task}". YOLOscope reads detection, pose and segmentation models.`);
  const inp = x.inputs[0]; if (!inp || inp.dims.length !== 4 || (inp.dims[1] && inp.dims[1] !== 3)) throw new Error('This model does not take one colour image.');
  if (inp.type === 10) throw new Error('This model expects half-precision input. Export it without half=True.');
  if (inp.type !== 1) throw new Error('This model does not take decimal image values. Export it without int8.');
  if (inp.dims[0] > 1) throw new Error('This model is fixed to several images at once. Export it with batch=1.');
  let names = {}; for (const t of (x.meta.names || '').matchAll(/(\d+):\s*(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)")/g)) names[+t[1]] = t[2] ?? t[3];
  const size = (x.meta.imgsz || '').match(/\d+/g)?.map(Number) || [640], ih = inp.dims[2] || size[0], iw = inp.dims[3] || size[1] || size[0], ids = Object.keys(x.blocks).map(Number).sort((a, b) => a - b), final = x.outputs[0].name;
  const stages = ids.slice(0, -1).filter(i => x.blocks[i].out !== final).map(i => ({ i, name: x.blocks[i].out, copy: x.blocks[i].op === 'Resize' }));
  if (m_local && !ort.env.wasm.wasmBinary) { ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = { mjs: URL.createObjectURL(new Blob([m_local.glue], { type: 'text/javascript' })) }; ort.env.wasm.wasmBinary = m_local.wasm; m_local = null; }
  if (!ort.env.wasm.wasmBinary) { say(id, 'progress', { text: 'Starting the model runtime' }); ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = { mjs: new URL('./ort-glue.js', import.meta.url).href }; const r = await fetch(new URL('./ort.wasm', import.meta.url)); if (!r.ok) throw new Error('The model runtime could not be loaded.'); ort.env.wasm.wasmBinary = await r.arrayBuffer(); }
  if (session) { await session.release(); session = null; } last = null; lastIn = null; keep = { bytes, inner: x.inner, convs: x.convs, init: x.init };
  const make = b => ort.InferenceSession.create(b, { executionProviders: ['wasm'] }); let open = stages;
  try { session = await make(stages.length ? expose(bytes, [...new Set([...stages.map(s => s.name), ...(x.dfl ? [x.dfl] : [])])]) : bytes); } catch { open = []; try { session = await make(bytes); } catch (e) { throw new Error('The runtime refused this model: ' + String(e.message).slice(0, 160)); } }
  const kpt = (x.meta.kpt_shape || '').match(/\d+/g)?.map(Number) || null, protos = task === 'segment' ? x.outputs.find(o => o.dims.length === 4)?.name || '' : '';
  info = { task, kpt, protos, input: inp.name, output: final, iw, ih, dynamic: !inp.dims[2], stages: open, dfl: open.length ? x.dfl : '', blocks: ids.length ? ids[ids.length - 1] + 1 : 0 };
  say(id, 'loaded', { info: { ...info, names, e2e: x.meta.end2end === 'True', nms: /'nms': True/.test(x.meta.args || '') } });
}
/* How different a box region is from the ring around it: per channel, scaled by that channel's spread, mean of the top tenth of channels. */
function contrast(t, b, std) {
  const [, C, H, W] = t.dims, d = t.data, x0 = Math.max(0, Math.floor(b[0] * W)), y0 = Math.max(0, Math.floor(b[1] * H)), x1 = Math.max(x0 + 1, Math.min(W, Math.ceil(b[2] * W))), y1 = Math.max(y0 + 1, Math.min(H, Math.ceil(b[3] * H)));
  const m = Math.max(1, Math.ceil(Math.max(x1 - x0, y1 - y0) / 2)), X0 = Math.max(0, x0 - m), Y0 = Math.max(0, y0 - m), X1 = Math.min(W, x1 + m), Y1 = Math.min(H, y1 + m), s = new Float32Array(C); let who = 0;
  for (let c = 0; c < C; c++) { let a = 0, all = 0; const o = c * H * W; for (let y = Y0; y < Y1; y++) for (let x = X0; x < X1; x++) { const v = d[o + y * W + x]; all += v; if (y >= y0 && y < y1 && x >= x0 && x < x1) a += v; } const n = (x1 - x0) * (y1 - y0), r = (X1 - X0) * (Y1 - Y0) - n; s[c] = r ? Math.abs(a / n - (all - a) / r) / (std[c] + 1e-6) : 0; if (s[c] > s[who]) who = c; }
  const q = Array.from(s).sort((a, b) => b - a), k = Math.max(1, Math.round(C / 10)); return [q.slice(0, k).reduce((a, b) => a + b, 0) / k, who];
}
const median = a => { a.sort((x, y) => x - y); return a.length ? a[a.length >> 1] : 0; };
async function run(id, m) {
  if (!session) throw new Error('Add a trained model first.');
  const feed = new ort.Tensor('float32', m.data, [1, 3, m.ih, m.iw]), t0 = performance.now(), r = await session.run({ [info.input]: feed }), ms = performance.now() - t0, o = r[info.output];
  if (m.lite) { const out = Float32Array.from(o.data); return say(id, 'result', { out, dims: Array.from(o.dims), stages: [], ms }, [out.buffer]); } /* a test set: boxes only, and the open image keeps its maps */
  last = { dfl: r[info.dfl] }; lastIn = feed; const stages = [], [bx0, by0, bx1, by1] = m.area; let seed = 1; const R = () => { seed = seed * 48271 % 2147483647; return seed / 2147483647; };
  for (const s of info.stages) {
    const t = r[s.name]; if (!t || t.dims.length !== 4) continue; last[s.i] = t; const [, C, H, W] = t.dims, d = t.data, n = H * W, std = new Float32Array(C);
    for (let c = 0; c < C; c++) { let a = 0, b = 0; for (let k = c * n; k < c * n + n; k++) { a += d[k]; b += d[k] * d[k]; } a /= n; std[c] = Math.sqrt(Math.max(0, b / n - a * a)); }
    const signal = m.boxes.map(b => { if (s.copy) return { v: null, channel: 0 }; const [v, who] = contrast(t, b, std), w = b[2] - b[0], h = b[3] - b[1], bg = []; for (let k = 0, tries = 0; k < 40 && tries < 400; tries++) { const x = bx0 + R() * Math.max(0, bx1 - bx0 - w), y = by0 + R() * Math.max(0, by1 - by0 - h); if (m.boxes.some(q => x < q[2] + w && x + w > q[0] - w && y < q[3] + h && y + h > q[1] - h)) continue; bg.push(contrast(t, [x, y, x + w, y + h], std)[0]); k++; } const md = median(bg); return { v: md > 0 ? v / md : null, beats: bg.length ? bg.filter(z => z < v).length / bg.length : null, channel: who }; });
    stages.push({ i: s.i, copy: s.copy, shape: [C, H, W], signal });
  }
  const out = Float32Array.from(o.data), pr = info.protos && r[info.protos] ? Float32Array.from(r[info.protos].data) : null; say(id, 'result', { out, dims: Array.from(o.dims), stages, ms, ...(pr ? { protos: pr, protoDims: Array.from(r[info.protos].dims).slice(1) } : {}) }, [out.buffer, ...(pr ? [pr.buffer] : [])]);
}
function map(id, m) {
  const t = last?.[m.block]; if (!t) throw new Error('Run the model first.'); const [, C, H, W] = t.dims, n = H * W, out = new Float32Array(n), d = t.data;
  if (m.channel == null) { for (let c = 0; c < C; c++) for (let k = 0, o = c * n; k < n; k++) out[k] += Math.abs(d[o + k]) / C; } else out.set(d.subarray(m.channel * n, m.channel * n + n));
  say(id, 'map', { map: out, w: W, h: H, block: m.block }, [out.buffer]);
}
/* The spread over distance bins for the four edges of one candidate box. */
function bins(id, m) {
  const t = last?.dfl; if (!t) throw new Error('This model has no distance bins.'); const d = t.dims.slice(1), four = d.indexOf(4), size = Math.max(...d), many = d.indexOf(size), b = [0, 1, 2].find(k => k !== four && k !== many), step = [d[1] * d[2], d[2], 1];
  say(id, 'bins', { bins: [0, 1, 2, 3].map(e => Array.from({ length: d[b] }, (_, k) => t.data[e * step[four] + k * step[b] + m.anchor * step[many]])) });
}
/* The numbers at one place of the image: the inputs and the output of a block and, on request, of its inner layers. */
function cell(t, fx, fy) { const [, C, H, W] = t.dims, x = Math.min(W - 1, Math.max(0, Math.floor(fx * W))), y = Math.min(H - 1, Math.max(0, Math.floor(fy * H))), n = H * W, v = new Float32Array(C); for (let c = 0; c < C; c++) v[c] = t.data[c * n + y * W + x]; return { shape: [C, H, W], cell: [x, y], v }; }
async function values(id, m) {
  if (!last || !lastIn) throw new Error('Run the model on an image first.'); const at = {}, map = t => t && t.dims.length === 4 && t.dims[0] === 1;
  m.froms.forEach((f, k) => { const t = f < 0 ? lastIn : last[f]; if (map(t)) at['in:' + k] = cell(t, m.fx, m.fy); }); if (map(last[m.block])) at.out = cell(last[m.block], m.fx, m.fy);
  const names = new Map(); for (const [key, path] of m.paths || []) { let hit = null; for (const n of keep?.inner[m.block] || []) if (n.path === path || n.path.startsWith(path + '.')) hit = n.out; if (hit) names.set(key, hit); }
  if (names.size) { let s = null; try { s = await ort.InferenceSession.create(expose(keep.bytes, [...new Set(names.values())]), { executionProviders: ['wasm'] }); const r = await s.run({ [info.input]: lastIn }); for (const [key, name] of names) if (map(r[name])) at[key] = cell(r[name], m.fx, m.fy); } catch { } finally { if (s) await s.release(); } }
  say(id, 'values', { at });
}
/* One convolution of a block, as the model really computes it: its input map, weights, bias, stride, padding and groups,
   and its output before the activation, so the page can show the kernel at work and check its own sum against the model. */
async function kernel(id, m) {
  if (!lastIn) throw new Error('Run the model on an image first.');
  const list = keep?.convs[m.block] || []; const c = list.find(q => q.path === m.path) || list.find(q => q.path.startsWith(m.path + '.') || q.path === m.path + '.conv') || (m.path ? null : list[0]);
  if (!c) throw new Error('This model has no such convolution in this block.');
  const W = keep.init[c.w], w = floats(W), b = c.b ? floats(keep.init[c.b]) : null; if (!w) throw new Error('The weights of this convolution could not be read.');
  let input = c.x === info.input ? lastIn : null, output = null, s = null;
  for (const [k, t] of Object.entries(last || {})) if (t && t.dims && k !== 'dfl' && info.stages.find(q => q.i === +k)?.name === c.x) input = t;
  try { s = await ort.InferenceSession.create(expose(keep.bytes, [...new Set([c.out, ...(input ? [] : [c.x])])]), { executionProviders: ['wasm'] }); const r = await s.run({ [info.input]: lastIn }); output = r[c.out]; if (!input) input = r[c.x]; }
  finally { if (s) await s.release(); }
  if (!input || input.dims.length !== 4 || !output) throw new Error('The input of this convolution could not be read.');
  const a = c.attrs, x = Float32Array.from(input.data), y = Float32Array.from(output.data);
  say(id, 'kernel', { path: c.path, input: x, inDims: Array.from(input.dims).slice(1), output: y, outDims: Array.from(output.dims).slice(1), w, wDims: W.dims, b, stride: a.strides || [1, 1], pads: a.pads || [0, 0, 0, 0], group: a.group || 1, dil: a.dilations || [1, 1] }, [x.buffer, y.buffer, w.buffer, ...(b ? [b.buffer] : [])]);
}
let queue = Promise.resolve();
onmessage = e => { const m = e.data; if (m.type === 'local') { m_local = m; return; } queue = queue.then(() => ({ load, run, map, bins, values, kernel })[m.type](m.id, m)).catch(x => say(m.id, 'error', { text: String(x?.message || x) })); };
