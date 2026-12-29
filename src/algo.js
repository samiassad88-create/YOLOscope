/* The algorithm of a block as equations: the general form, and the same with this block's numbers.
   Built from the inner steps of the cost model, so it follows every change of the network. No DOM. */
const Algo = (() => {
const B = Bench, X = ' \\times ', dims = s => s.join(X), R = s => `\\mathbb{R}^{${dims(s)}}`, op = t => `\\operatorname{${t}}`, int = v => Math.round(v).toLocaleString('en-US').replace(/,/g, '{,}');
/* Words inside an equation. Works in KaTeX, in LaTeX and in Markdown: no dollar sign inside. */
const words = t => String(t).split('×').map(p => `\\text{${p.replace(/([&%#_{}$])/g, '\\$1').replace(/[^\x20-\x7e]/g, '')}}`).join(' \\times ');
const LEGEND = {
  conv: ['Convolution', '(W * x)[o,i,j] = \\sum_{c}\\sum_{p,q} W[o,c,p,q]\\; x[c,\\, s\\,i + p,\\, s\\,j + q]', 'Stride s, with zero padding. With g groups a filter reads only c1/g input channels. "dw" (depthwise) means g = c1: one filter per channel.'],
  size: ['Size after a convolution or a pooling', "H' = \\left\\lfloor \\frac{H + 2p - d\\,(k-1) - 1}{s} \\right\\rfloor + 1", 'Kernel k, stride s, padding p, dilation d. The width follows the same rule.'],
  count: ['Parameters of a convolution', 'k \\cdot k \\cdot \\frac{c_1}{g} \\cdot c_2 \\;+\\; c_2\\ (\\text{bias}) \\;+\\; 2\\,c_2\\ (\\text{BN})', 'The bias and the batch norm terms count only where the step has them.'],
  bn: ['Batch norm (BN)', '\\operatorname{BN}(z)[c] = \\gamma_c\\, \\frac{z[c] - \\mu_c}{\\sqrt{\\sigma_c^2 + \\epsilon}} + \\beta_c', 'Two learned numbers per channel. For inference it is merged into the convolution before it.'],
  SiLU: ['SiLU', '\\operatorname{SiLU}(z) = \\frac{z}{1 + e^{-z}}', ''], ReLU: ['ReLU', '\\operatorname{ReLU}(z) = \\max(0, z)', ''], LeakyReLU: ['LeakyReLU', '\\operatorname{LeakyReLU}_{a}(z) = \\max(a\\,z,\\, z)', 'a = 0.1 as the activation of the network.'],
  Hardswish: ['Hardswish', '\\operatorname{Hardswish}(z) = z \\cdot \\frac{\\min(\\max(z + 3,\\, 0),\\, 6)}{6}', ''], GELU: ['GELU', '\\operatorname{GELU}(z) = z\\,\\Phi(z)', 'Phi is the standard normal distribution function.'], Mish: ['Mish', '\\operatorname{Mish}(z) = z \\tanh\\!\\big(\\ln(1 + e^{z})\\big)', ''],
  sigmoid: ['Sigmoid', '\\sigma(z) = \\frac{1}{1 + e^{-z}}', 'Turns any number into a weight between 0 and 1.'],
  softmax: ['Softmax', '\\operatorname{softmax}_j(z_j) = \\frac{e^{z_j}}{\\sum_{l} e^{z_l}}', 'Weights that are positive and add up to 1.'],
  cat: ['Concatenation', '\\operatorname{cat}(a, b) = [\\,a;\\, b\\,]', 'Stacks the channels of maps that have the same height and width.'],
  slice: ['Channel slice', 'x[\\,l{:}h\\,]', 'Channels l to h - 1 of x.'],
  maxpool: ['Max pooling', '\\operatorname{maxpool}_{k \\times k}(x)[c,i,j] = \\max_{p,q \\in \\text{window}} x[c,\\, s\\,i + p,\\, s\\,j + q]', 'The largest value in a k by k window.'],
  avgpool: ['Average pooling', '\\operatorname{avgpool}_{s \\times s}(x)[c,i,j] = \\frac{1}{s^2} \\sum_{p,q=0}^{s-1} x[c,\\, s\\,i + p,\\, s\\,j + q]', ''],
  up: ['Nearest upsampling', '\\operatorname{up}_{\\times s}(x)[c,i,j] = x[c,\\, \\lfloor i/s \\rfloor,\\, \\lfloor j/s \\rfloor]', 'Each cell is copied s by s times. No new detail is added.'],
  odot: ['Cell-by-cell product', '(a \\odot w)[c,i,j] = a[c,i,j] \\cdot w[c,i,j]', 'A weight with size 1 along an axis is repeated along that axis.'],
  attn: ['Attention', 'A_{ij} = \\operatorname{softmax}_j\\!\\Big(\\frac{q_i^{\\top} k_j}{\\sqrt{d_k}}\\Big),\\qquad \\text{out}_i = \\sum_j A_{ij}\\, v_j', 'Cell i asks with its query q, every cell j answers with its key k, and the values v are mixed with the weights A. Each head does this on its own channels.'],
  ln: ['Layer norm (LN)', '\\operatorname{LN}(z)[c] = \\gamma_c\\, \\frac{z[c] - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} + \\beta_c', 'The mean and spread are taken over the channels of one cell, not over the images of a batch.'],
  linear: ['Linear layer per cell', '(W z + b)[o] = \\sum_c W[o,c]\\, z[c] + b[o]', 'The same weights for every cell. It is the same as a 1 × 1 convolution.'],
  ReLU6: ['ReLU6', '\\operatorname{ReLU6}(z) = \\min(\\max(0, z),\\, 6)', ''], Hardsigmoid: ['Hardsigmoid', '\\operatorname{Hardsigmoid}(z) = \\frac{\\min(\\max(z + 3,\\, 0),\\, 6)}{6}', ''], Sigmoid: ['Sigmoid', '\\operatorname{Sigmoid}(z) = \\frac{1}{1 + e^{-z}}', ''],
  graph: ['Graph links', '\\mathcal{N}(i) = \\text{the } k \\text{ nodes } j \\text{ with the largest } \\frac{f_i^{\\top} f_j}{\\lVert f_i \\rVert\\, \\lVert f_j \\rVert}', 'Each cell is a node. Links go to the nodes with the most similar features, wherever they are. A node is always linked to itself.'],
  dfl: ['Distance from bins (DFL)', 'd = \\sum_{b=0}^{R-1} b \\cdot \\operatorname{softmax}_b(z_b)', 'The expected value over R distance bins, in cells of that output scale.'],
  box: ['Box from distances', '(x_1, y_1) = s\\,(p - d_{lt}),\\qquad (x_2, y_2) = s\\,(p + d_{rb})', 'p is the centre of the cell, s the stride of its scale, d the distances to the left-top and right-bottom edges.']
};
const convGroup = o => { if (!o.kids || !o.kids.every(k => k.fuse && ['conv', 'bn', 'act'].includes(k.fuse.type))) return null; const w = o.kids.find(k => k.fuse.type === 'conv'); return w ? { f: w.fuse, bn: o.kids.some(k => k.fuse.type === 'bn'), act: o.kids.find(k => k.fuse.type === 'act')?.title || '' } : null; };
const sizeAfter = (H, f) => Math.floor((H + 2 * f.pad - f.d * (f.k - 1) - 1) / f.s) + 1;

/* One inner step as an equation. a: symbols of its inputs, sh: their shapes, k: its number. */
function describe(o, a, k, sh, ctx) {
  const T = o.title, [c, h, w] = o.out, W = `W_{${k}}`, b = `b_{${k}}`, x = a[0], C0 = sh[0]?.[0], here = [], keys = [], cg = convGroup(o), f = cg ? cg.f : o.fuse?.type === 'conv' ? o.fuse : null; let rhs, pt = null, m, counted = false;
  const heads = () => +(/(\d+) heads?/.exec(o.why || '') || [0, 1])[1], arrow = () => { if (sh[0] && sh[0].join() !== o.out.join()) here.push(`${dims(sh[0])} \\;\\rightarrow\\; ${dims(o.out)}`); };
  if (f) {
    const dw = f.g > 1 && f.g === f.c1; rhs = `${W} ${dw ? '*_{\\mathrm{dw}}' : f.g > 1 ? `*_{g}` : '*'} ${x}`; if (f.bias) rhs += ` + ${b}`; if (cg?.bn) rhs = `${op('BN')}(${rhs})`; if (cg?.act) rhs = `${op(cg.act)}\\big(${rhs}\\big)`;
    keys.push('conv'); if (cg?.bn) keys.push('bn'); if (cg?.act) keys.push(cg.act);
    here.push(`${W} \\in ${R([f.c2, f.c1 / f.g, f.k, f.k])}`, `s = ${f.s},\\; p = ${f.pad}${f.d > 1 ? `,\\; d = ${f.d}` : ''}${f.g > 1 ? `,\\; g = ${f.g}` : ''}`);
    if ((f.s > 1 || f.h !== h) && sizeAfter(f.h, f) === h) { here.push(`H' = \\left\\lfloor \\frac{${f.h} + 2 \\cdot ${f.pad} - ${f.d > 1 ? `${f.d} \\cdot ${f.k - 1} - 1` : f.k}}{${f.s}} \\right\\rfloor + 1 = ${h}`); keys.push('size'); }
    const parts = [`${f.k} \\cdot ${f.k} \\cdot ${f.c1 / f.g} \\cdot ${f.c2}`], sum = f.k * f.k * f.c1 / f.g * f.c2 + (f.bias ? f.c2 : 0) + (cg?.bn ? 2 * f.c2 : 0); if (f.bias) parts.push(`${f.c2}`); if (cg?.bn) parts.push(`2 \\cdot ${f.c2}`);
    if (sum === o.p) { here.push(`${parts.join(' + ')} = ${int(o.p)} ${words(' parameters')}`); keys.push('count'); counted = true; }
  }
  else if ((m = /^Split: (first|second) half/.exec(T))) { const lo = m[1] === 'first' ? 0 : C0 - c; rhs = `${x}[\\,${lo}{:}${lo + c}\\,]`; here.push(`${words('channels ')}${lo}${words(' to ')}${lo + c - 1}${words(' of ')}${C0}`); pt = { op: 'slice', lo, hi: lo + c }; keys.push('slice'); }
  else if (o.fuse?.type === 'bn') { rhs = `${op('BN')}(${x})`; keys.push('bn'); if (o.p) { here.push(`2 \\cdot ${c} = ${int(o.p)}${words(' parameters')}`); counted = o.p === 2 * c; } }
  else if (o.fuse?.type === 'act') { rhs = `${op(T)}(${x})`; keys.push(T); }
  else if (T === 'Layer norm') { rhs = `${op('LN')}(${x})`; keys.push('ln'); here.push(words('over the channels of each cell'), `2 \\cdot ${c} = ${int(2 * c)}${words(' parameters')}`); counted = o.p === 2 * c; }
  else if (T === 'Linear' && o.lin) { const l = o.lin; rhs = `${W}\\, ${x}${l.bias ? ` + ${b}` : ''}`; keys.push('linear'); here.push(`${W} \\in ${R([l.c2, l.c1])}${words(', the same for every cell')}`, `${l.c1} \\cdot ${l.c2}${l.bias ? ` + ${l.c2}` : ''} = ${int(o.p)}${words(' parameters')}`); counted = true; }
  else if (T === 'Learned scale') { rhs = `\\gamma_{${k}}`; here.push(`\\gamma_{${k}} \\in ${R([c])}${words(', one number per channel, learned')}`); }
  else if (T === 'Multiply cell by cell') { rhs = a.join(' \\odot '); keys.push('odot'); }
  else if (o.fuse?.type === 'add' || T === 'Add' || T === 'Add the other maps') { rhs = a.join(' + '); pt = { op: 'add' }; here.push(words('cell by cell')); }
  else if (o.fuse?.type === 'cat' || T === 'Concat') { rhs = `${op('cat')}(${a.join(',\\, ')})`; here.push(`${sh.map(s => s[0]).join(' + ')} = ${c} ${words(' channels')}`); pt = { op: 'cat' }; keys.push('cat'); }
  else if ((m = /^Max pool (\d+) × \d+(?:, stride (\d+))?/.exec(T))) { const kk = +m[1], s = +(m[2] || 1); rhs = `${op('maxpool')}_{${kk}${X}${kk}}(${x})`; here.push(`s = ${s}${ctx.module === 'SPPF' ? `,\\; p = ${kk >> 1}` : ''}`); arrow(); keys.push('maxpool'); }
  else if ((m = /^(?:Upsample|Enlarge) × (\d+)(?:, (\w+))?/.exec(T))) { rhs = `${op('up')}_{${X}${m[1]}}${m[2] && m[2] !== 'nearest' ? `^{${words(m[2])}}` : ''}(${x})`; arrow(); if (!m[2] || m[2] === 'nearest') keys.push('up'); }
  else if ((m = /^Average × 1\/(\d+)/.exec(T) || /^Average (\d+) × \d+ cells/.exec(T))) { rhs = `${op('avgpool')}_{${m[1]}${X}${m[1]}}(${x})`; arrow(); keys.push('avgpool'); }
  else if (T === 'Average over the map') { rhs = `\\frac{1}{H W} \\sum_{i,j} ${x}[\\,\\cdot\\,, i, j]`; here.push(`H W = ${sh[0][1]} \\cdot ${sh[0][2]} = ${int(sh[0][1] * sh[0][2])}`, `${c} ${words(' numbers, one per channel')}`); }
  else if (T === 'Average and maximum over the map') { rhs = `\\Big(\\operatorname{mean}_{i,j}\\, ${x},\\;\\; \\max_{i,j}\\, ${x}\\Big)`; here.push(`2 \\cdot ${c} ${words(' numbers')}`); }
  else if (T === 'Squeeze' || T === 'Expand') { const bias = o.p === C0 * c + c, pair = ctx.module === 'CBAMAttn'; rhs = `${W}\\, ${x}${bias ? ` + ${b}` : ''}`; if (T === 'Squeeze') { rhs = `${op('ReLU')}(${rhs})`; keys.push('ReLU'); } here.push(`${W} \\in ${R([c, C0])}`); if (pair) here.push(words('the same weights for the average and the maximum')); if (o.p === C0 * c + (bias ? c : 0)) { here.push(`${C0} \\cdot ${c}${bias ? ` + ${c}` : ''} = ${int(o.p)} ${words(' parameters')}`); counted = true; } }
  else if ((m = /^1D conv, size (\d+)/.exec(T))) { rhs = `${W} *_{\\mathrm{1D}} ${x}`; here.push(`${W} \\in ${R([m[1]])}`, words('each channel looks at its neighbours in the channel list')); }
  else if (T === 'Channel average and maximum') { rhs = `${op('cat')}\\Big(\\operatorname{mean}_{c}\\, ${x},\\;\\; \\max_{c}\\, ${x}\\Big)`; arrow(); keys.push('cat'); }
  else if ((m = /^Conv (\d+) × \d+, plain/.exec(T))) { const bias = o.p === m[1] * m[1] * C0 * c + c; rhs = `${W} * ${x}${bias ? ` + ${b}` : ''}`; here.push(`${W} \\in ${R([c, C0, m[1], m[1]])}`); keys.push('conv'); }
  else if (T === 'Average per row and per column') { rhs = `${op('cat')}\\Big(\\operatorname{mean}_{j}\\, ${x},\\;\\; \\operatorname{mean}_{i}\\, ${x}\\Big)`; here.push(`H + W = ${sh[0][1]} + ${sh[0][2]} = ${h * w} ${words(' values per channel')}`); keys.push('cat'); }
  else if (T === 'Row weights' || T === 'Column weights') { const row = T[0] === 'R'; rhs = `${W}\\, ${x}^{\\mathrm{${row ? 'row' : 'col'}}} + ${b}`; here.push(`${W} \\in ${R([c, C0])}`, words(row ? 'the first H values: one per row' : 'the last W values: one per column')); }
  else if (T === 'Multiply' || T === 'Multiply by the gate') {
    const second = ctx.byId[o.from[1]]; keys.push('odot', 'sigmoid');
    if (ctx.module === 'CBAMAttn' && second?.title === 'Expand') rhs = `${x} \\odot \\sigma\\big(${a[1]}^{\\mathrm{avg}} + ${a[1]}^{\\mathrm{max}}\\big)`; else rhs = `${x}${a.slice(1).map(v => ` \\odot \\sigma(${v})`).join('')}`;
    here.push(words(a.length > 2 ? 'a row weight and a column weight for each cell' : sh[1] && sh[1][1] === 1 && sh[1][2] === 1 ? 'one weight per channel' : sh[1] && sh[1][0] === 1 ? 'one weight per cell' : 'one weight per value'));
  }
  else if (T === 'Shuffle channels') { rhs = `${op('shuffle')}(${a.join(',\\, ')})`; here.push(`y[2n] = ${a[0]}[n],\\quad y[2n+1] = ${a[1]}[n]`); }
  else if (T === 'Values') { rhs = `${op('values')}(${x})`; here.push(`${c}${words(' of the ')}${C0}${words(' channels: the part that carries the content')}`); }
  else if (T === 'Keys and values') { rhs = `${op('keys,values')}(${x})`; here.push(`${C0} = ${C0 / 2} + ${C0 / 2}${words(' channels: keys and values')}`); }
  else if ((m = /^Compare (\d+) × \d+(?:, (\d+) times)?/.exec(T))) {
    const n = +m[1], hd = heads(), dv = c / hd, dk = C0 === 3 * c ? dv : (C0 - c) / (2 * hd); rhs = `\\Big[\\, \\sum_{j} A_{ij}\\, v_j \\Big]_{i}`; keys.push('attn', 'softmax');
    here.push(`A_{ij} = \\operatorname{softmax}_j\\!\\Big(\\frac{q_i^{\\top} k_j}{\\sqrt{${dk}}}\\Big)`, `[\\,q;\\, k;\\, v\\,] = ${x}`, `N = ${int(n)}${words(m[2] ? ` cells in each of ${m[2]} areas` : ' cells: the whole map')}`, `${hd}${words(hd > 1 ? ' heads' : ' head')},\\; d_k = ${dk},\\; d_v = ${dv}`, `N^2 = ${int(n * n)}${words(` pairs${m[2] ? ' per area' : ''}`)}`);
  }
  else if ((m = /^Compare inside (\d+) × \d+ windows/.exec(T))) { const n = m[1] * m[1], hd = heads(), dk = c / hd; rhs = `\\Big[\\, \\sum_{j \\in \\mathcal{W}(i)} A_{ij}\\, v_j \\Big]_{i}`; keys.push('attn', 'softmax'); here.push(`A_{ij} = \\operatorname{softmax}_j\\!\\Big(\\frac{q_i^{\\top} k_j}{\\sqrt{${dk}}}\\Big)`, `q = ${a[0]},\\quad [\\,k;\\, v\\,] = ${a[1]}`, `\\mathcal{W}(i):${words(` the ${m[1]} x ${m[1]} window of cell i, `)}${n}${words(' cells')}`, `${hd}${words(hd > 1 ? ' heads' : ' head')},\\; d_k = ${dk}`); }
  else if ((m = /^Find (\d+) links per node/.exec(T))) { const n = sh[0][1] * sh[0][2]; rhs = `\\Big[\\, \\mathcal{N}(i) \\Big]_{i}`; keys.push('graph'); here.push(`f = ${x}`, `k = ${m[1]},\\; ${int(n)}${words(' nodes')}`, `${int(n)}^2 = ${int(n * n)}${words(' pairs compared')}`); }
  else if (T === 'Average the linked nodes') { rhs = `\\Big[\\, \\frac{1}{k} \\sum_{j \\in \\mathcal{N}(i)} ${a[0]}[j] \\Big]_{i}`; here.push(`\\mathcal{N} = ${a[1]}`, words('every linked node counts the same')); }
  else if (T === 'Score every link') { rhs = `${op('LeakyReLU')}_{0.2}\\big(${W}\\,[\\,v_i;\\, v_j\\,] + ${b}\\big)`; here.push(`v = ${a[0]},\\quad j \\in \\mathcal{N}(i) = ${a[1]}`, `${W} \\in ${R([1, 2 * C0])}`); keys.push('LeakyReLU'); }
  else if (T === 'Weighted sum of links') { rhs = `\\Big[\\, \\sum_{j \\in \\mathcal{N}(i)} \\operatorname{softmax}_j(e_{ij})\\; v_j \\Big]_{i}`; here.push(`v = ${a[0]},\\quad e = ${a[1]}`); keys.push('softmax'); }
  else if ((m = /^Attention over (\d+) links/.exec(T))) { rhs = `\\Big[\\, \\sum_{j \\in \\mathcal{N}(i)} \\operatorname{softmax}_j\\!\\Big(\\frac{q_i^{\\top} k_j}{\\sqrt{${c}}}\\Big)\\, v_j \\Big]_{i}`; here.push(`q = ${a[0]},\\quad [\\,k;\\, v\\,] = ${a[1]},\\quad \\mathcal{N} = ${a[2]}`, `k = ${m[1]}${words(' links per node')}`); keys.push('attn', 'softmax'); }
  else if (T === 'DFL: bins to distances') { const A = sh.map(s => s[1] * s[2]), bins = sh[0][0] / 4; rhs = `\\Big[\\, \\sum_{b=0}^{${bins - 1}} b \\cdot \\operatorname{softmax}_b(z_{a,e,b}) \\Big]_{a,e}`; keys.push('dfl', 'softmax'); counted = true; here.push(`z = ${op('cat')}(${a.join(',\\, ')})`, `R = ${bins}${words(' bins for each of the 4 edges e')}`, `${A.map(int).join(' + ')} = ${int(A.reduce((p, q) => p + q, 0))}${words(' candidate boxes a')}`); if (o.p) here.push(`${int(o.p)}${words(' fixed numbers, 0 to ')}${bins - 1}${words(': counted as parameters, but not trained')}`); }
  else if (T === 'Decode boxes') { const A = sh.map(s => s[1] * s[2]); rhs = `${op('cat')}(${a.join(',\\, ')})`; here.push(words('4 edge distances per candidate box, read directly'), `${A.map(int).join(' + ')} = ${int(A.reduce((p, q) => p + q, 0))}${words(' candidate boxes')}`); keys.push('cat'); }
  else if (T === 'Boxes and scores') { rhs = `\\big(\\, s\\,(p - d_{lt}),\\;\\; s\\,(p + d_{rb}),\\;\\; \\sigma(z_{\\mathrm{cls}}) \\,\\big)`; keys.push('box', 'sigmoid'); here.push(`d = ${a[0]},\\quad z_{\\mathrm{cls}} = ${op('cat')}(${a.slice(1).join(',\\, ')})`, `s \\in \\{${ctx.strides.join(', ')}\\}`, `4 + ${c - 4} = ${c}${words(' numbers for each of ')}${int(h)}${words(' boxes')}`); }
  else if (ctx.own) { rhs = `${words(ctx.module)}(${a.join(',\\, ')})`; here.push(words('your own code')); }
  else { rhs = `${words(T)}(${a.join(',\\, ')})`; arrow(); }
  if (o.p > 0 && !counted) here.push(`${int(o.p)}${words(' parameters')}`);
  return { rhs, here, keys, pt };
}

/* The whole block: inputs, numbered steps (groups keep their own steps as kids), and the keys of the rules it uses. */
function block(g, id, ev) {
  const i = B.at(g, id), n = g.nodes[i], r = ev.nodes[id]; if (!r?.out) return null; const it = B.interior(g, id, ev), own = B.M[n.module].own || null;
  if (it.ops.length > 1 && it.ops.every(o => !o.kids && o.fuse && ['conv', 'bn', 'act'].includes(o.fuse.type))) { const w = it.ops.find(o => o.fuse.type === 'conv'), z = it.ops[it.ops.length - 1]; it.ops = [{ id: 'all', title: `${w.fuse.g > 1 && w.fuse.g === w.fuse.c1 ? 'Depthwise conv' : 'Conv'} ${w.fuse.k} × ${w.fuse.k}`, kind: 'conv', from: w.from, out: z.out, p: it.ops.reduce((t, o) => t + (o.p || 0), 0), m: it.ops.reduce((t, o) => t + (o.m || 0), 0), path: '', why: w.why, kids: it.ops }]; }
  const sym = {}, shape = {}, canon = {}, keys = new Set(), flat = []; let k = 0;
  it.inputs.forEach((x, q) => { sym[x.id] = it.inputs.length > 1 ? `x_{${q + 1}}` : 'x'; shape[x.id] = x.out; canon[x.id] = 'in:' + q; });
  let end = it.ops[it.ops.length - 1]; while (end.kids && !convGroup(end)) end = end.kids[end.kids.length - 1];
  const ctx = { module: n.module, own, pools: 0, byId: {}, strides: it.inputs.map(x => x.jump).filter(Number.isFinite) }, index = L => L.forEach(o => { ctx.byId[o.id] = o; if (o.kids) index(o.kids); }); index(it.ops);
  const walk = L => { const out = []; let prev = null; for (const o of L) {
    const from = o.from.filter(f => sym[f] !== undefined), a = from.map(f => sym[f]), sh = from.map(f => shape[f]);
    if (o.kids && !convGroup(o)) {
      const kids = walk(o.kids), last = o.kids[o.kids.length - 1], sig = [o.title.replace(/\d+/g, '#'), o.out.join(), o.p, o.kids.length].join('|'); sym[o.id] = sym[last.id]; shape[o.id] = o.out; canon[o.id] = canon[last.id];
      const s = { group: true, id: o.id, title: o.title, lhs: sym[o.id], rhs: `${words(o.title)}(${a.join(',\\, ')})`, out: o.out, p: o.p, m: o.m, why: o.why, path: o.path, kids, sig, rep: 1, of: 1 };
      if (prev && prev.sig === sig) s.rep = prev.rep + 1; prev = s; out.push(s);
    } else {
      k++; const d = describe(o, a, k, sh, ctx), lhs = o === end ? 'y' : `u_{${k}}`; sym[o.id] = lhs; shape[o.id] = o.out; canon[o.id] = o.id; (o.kids || []).forEach(q => { sym[q.id] = lhs; shape[q.id] = o.out; canon[q.id] = o.id; }); d.keys.forEach(q => keys.add(q));
      const s = { n: k, id: o.id, title: o.title, lhs, rhs: d.rhs, here: d.here, out: o.out, p: o.p, m: o.m, why: o.why, path: o.path ?? (ctx.module === 'SPPF' && /^Max pool/.test(o.title) ? ['m', 'm_1', 'm_2'][ctx.pools++] : undefined), from: from.map(f => canon[f]), pt: d.pt }; flat.push(s); out.push(s); prev = null;
    } }
    out.forEach((s, q) => { if (s.group) { let e = q; while (out[e + 1]?.group && out[e + 1].sig === s.sig) e++; s.of = out[e].rep; } }); return out; };
  const steps = walk(it.ops);
  return { id, index: i, module: n.module, inputs: it.inputs.map((x, q) => ({ sym: sym[x.id], shape: x.out, title: x.title, key: 'in:' + q })), out: n.module === 'Detect' ? end.out : r.out, steps, flat, params: r.params, gflops: r.gflops, keys: [...keys], own, eq: own?.eq || '' };
}
const legend = keys => Object.keys(LEGEND).filter(k => keys.includes(k)).map(k => ({ key: k, name: LEGEND[k][0], tex: LEGEND[k][1], text: LEGEND[k][2] }));

/* The whole network, one line per block. */
function network(g, ev) {
  return g.nodes.map((n, i) => { const r = ev.nodes[n.id], a = n.from.map(f => f === B.INPUT ? 'I' : `x_{${B.at(g, f)}}`), conv = /^(Conv|DWConv|GhostConv|SCDown|RepConv)$/.test(n.module), k = conv && Number.isFinite(+n.args[1]) ? +n.args[1] : 1, s = conv && Number.isFinite(+n.args[2]) ? +n.args[2] : 1, rep = n.repeats > 1 ? B.scaledRepeats(g, n.repeats) : 1;
    const sub = conv ? `_{${k}${X}${k}${s > 1 ? `,\\, s=${s}` : ''}}` : rep > 1 ? `_{n=${rep}}` : '';
    return { i, lhs: `x_{${i}}`, rhs: `${words(n.module.replace('nn.', ''))}${sub}(${a.join(',\\, ')})`, out: r?.out || null, params: r?.params ?? null, detect: n.module === 'Detect' }; });
}

/* Numbers at one cell: steps that only slice, add or stack can be worked out from their inputs. */
function derive(blk, at) {
  for (const s of blk.flat) { if (at[s.id] || !s.pt) continue; const v = s.from.map(f => at[f]); if (!v.length || v.some(q => !q)) continue; const first = v[0];
    if (s.pt.op === 'slice') at[s.id] = { ...first, shape: s.out, v: first.v.slice(s.pt.lo, s.pt.hi), derived: true };
    else if (s.pt.op === 'add' && v.every(q => q.v.length === first.v.length && q.cell.join() === first.cell.join())) at[s.id] = { ...first, shape: s.out, v: first.v.map((_, c) => v.reduce((t, q) => t + q.v[c], 0)), derived: true };
    else if (s.pt.op === 'cat' && v.every(q => q.cell.join() === first.cell.join())) { const all = new Float32Array(v.reduce((t, q) => t + q.v.length, 0)); let p = 0; v.forEach(q => { all.set(q.v, p); p += q.v.length; }); at[s.id] = { ...first, shape: s.out, v: all, derived: true }; } }
  return at;
}
return { block, legend, network, derive, words, dims, R, int, LEGEND };
})();
