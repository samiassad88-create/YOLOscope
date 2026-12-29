/* ---------- the algorithm of the selected block ---------- */
let ali = null, gBase = null;
const tex = t => `<span class="tex" data-tex="${esc(t)}">${esc(t)}</span>`;
function renderMath(root) { if (!window.katex) return; root.querySelectorAll('[data-tex]').forEach(el => { const t = el.dataset.tex; el.removeAttribute('data-tex'); try { katex.render(t, el, { throwOnError: false }); } catch { } }); }
addEventListener('katex', () => renderMath(document.body));
function stepHTML(s) {
  if (s.group) return `<details class="grp"${s.rep === 1 ? ' open' : ''}><summary>${tex(`${s.lhs} = ${s.rhs}`)}<small>${esc(s.title)}${s.of > 1 ? `, ${s.rep} of ${s.of}` : ''} · ${N(s.p)} parameters · ${s.out.join(' × ')}</small></summary>${s.kids.map(stepHTML).join('')}</details>`;
  return `<div class="st"><b class="k">${s.n}</b><div><div class="eq">${tex(`${s.lhs} = ${s.rhs}`)}</div><div class="what">${esc(s.title)} <span class="num">→ ${s.out.join(' × ')}</span></div>${s.here.map(h => `<div class="here">${tex(h)}</div>`).join('')}<div class="val" data-val="${esc(s.id)}"></div></div></div>`;
}
const legendHTML = keys => { const L = Algo.legend(keys); return L.length ? `<details class="grp"><summary>Rules and symbols<small>The general form of every operation used above</small></summary>${L.map(l => `<div class="st"><b class="k"></b><div><div class="what">${esc(l.name)}</div><div class="eq">${tex(l.tex)}</div>${l.text ? `<div class="here">${esc(l.text)}</div>` : ''}</div></div>`).join('')}</details>` : ''; };
function baselineHTML(n, blk) {
  let o = ''; try {
    ali ||= B.align(gBase, G()); const j = B.at(G(), n.id), ch = ali.changed.find(p => p[1] === j), same = ali.same.find(p => p[1] === j), pct = (a, b) => b ? ` (${a >= b ? '+' : '−'}${Math.abs((a / b - 1) * 100).toFixed(1)}%)` : '';
    if (ali.added.includes(j)) return '<p class="small"><b>New block.</b> The baseline has no block at this place.</p>';
    const p = ch || same; if (!p) return ''; const bn = gBase.nodes[p[0]], rb = evBase.nodes[bn.id], r = ev.nodes[n.id]; if (!rb?.out) return '';
    const inSame = rb.inputs.map(s => (s || []).join()).join('|') === r.inputs.map(s => (s || []).join()).join('|');
    if (same && inSame && rb.params === r.params) return '';
    if (same) return `<p class="small"><b>Same block as in the baseline</b>, but it receives ${r.inputs.map(s => s.join(' × ')).join(' and ')} instead of ${rb.inputs.map(s => s.join(' × ')).join(' and ')}. Parameters: ${N(rb.params)} → ${N(r.params)}${pct(r.params, rb.params)}.</p>`;
    const bb = Algo.block(gBase, bn.id, evBase);
    o = `<p class="small"><b>Changed block.</b> In the baseline this is block ${p[0]}, ${esc(short(bn.module))}. Parameters: ${N(rb.params)} → ${N(r.params)}${pct(r.params, rb.params)}. GFLOPs: ${rb.gflops.toFixed(3)} → ${r.gflops.toFixed(3)}.</p><details class="grp"><summary>Baseline version: ${esc(short(bn.module))}<small>${bb.inputs.map(x => x.shape.join(' × ')).join(', ')} → ${bb.out.join(' × ')} · ${N(rb.params)} parameters</small></summary>${bb.steps.map(stepHTML).join('').replace(/ data-val="[^"]*"/g, '')}</details>`;
  } catch { } return o;
}
function algoHTML(n) {
  let blk = null; try { blk = Algo.block(G(), n.id, ev); } catch { } if (!blk) return '';
  let o = `<details id="algo"${S.algo ? ' open' : ''}><summary>Algorithm</summary><p class="dim small">Every step as an equation, then the same step with the numbers of this block. They follow each change of the network.</p><div id="valbar" class="small"></div>${!window.katex && document.readyState === 'complete' ? '<p class="dim small">The equations show as LaTeX text, because the file katex.js is missing next to this page. Unpack the whole zip into one folder.</p>' : ''}`;
  o += blk.inputs.map(x => `<div class="st"><b class="k">in</b><div><div class="eq">${tex(`${x.sym} \\in ${Algo.R(x.shape)}`)}</div><div class="what">${esc(x.title)}</div><div class="val" data-val="${x.key}"></div></div></div>`).join('');
  if (blk.own) o += blk.eq ? `<div class="st"><b class="k"></b><div><div class="what">Your formula for ${esc(blk.module)}</div>${blk.eq.split(/\n+/).filter(t => t.trim()).map(t => `<div class="eq">${tex(t.trim())}</div>`).join('')}</div></div>` : '<p class="dim small">YOLOscope cannot read equations out of Python code. Write the formula of this module under Ablate, Design, "Write your own module", and it shows here and in the report.</p>';
  o += blk.steps.map(stepHTML).join('');
  o += `<div class="st"><b class="k">out</b><div><div class="eq">${tex(`y \\in ${Algo.R(blk.out)}`)}</div><div class="what">${N(blk.params)} parameters in ${blk.flat.length} step${blk.flat.length > 1 ? 's' : ''}</div></div></div>`;
  return o + baselineHTML(n, blk) + legendHTML(blk.keys) + '</details>';
}
let valSeq = 0;
const fmtVals = q => { const v = Array.from(q.v), k = v.reduce((b, x, i) => x > v[b] ? i : b, 0), f = x => (Math.abs(x) >= 100 ? x.toFixed(1) : x.toFixed(3)).replace('-', '−'); return `<span class="num">[${v.slice(0, 4).map(f).join(', ')}${v.length > 4 ? ', …' : ''}]</span> <span class="dim">${v.length} value${v.length > 1 ? 's' : ''} at cell ${q.cell[0]}, ${q.cell[1]} of ${q.shape[2]} × ${q.shape[1]}${v.length > 4 ? `. Largest ${f(v[k])} in channel ${k}` : ''}${q.derived ? '. Worked out from the step before' : ''}</span>`; };
async function algoValues(deep) {
  const n = node(), bar = $('valbar'); if (!n || !bar || !S.algo || S.tab !== 'block') return; const id = ++valSeq;
  if (!I.st.model || !I.st.res) { bar.innerHTML = '<span class="dim">For real numbers of an image here, add an image and a trained model in the Image tab.</span>'; return; }
  if (!I.hasMaps()) { bar.innerHTML = '<span class="dim">The trained model has other blocks than this network, so it has no numbers for this block.</span>'; return; }
  const g = G(), blk = Algo.block(g, n.id, ev); if (deep) bar.innerHTML = '<span class="dim">Running the model once more to read the inner steps of this block…</span>';
  try {
    const r = await I.values(B.at(g, n.id), n.from.map(f => f === B.INPUT ? -1 : B.at(g, f)), deep ? blk.flat.filter(s => s.path).map(s => [s.id, s.path]) : []); if (id !== valSeq || node()?.id !== n.id || !$('valbar')) return;
    const at = r.at, end = blk.flat[blk.flat.length - 1]; if (at.out && !at[end.id]) at[end.id] = at.out; Algo.derive(blk, at); let shown = 0;
    document.querySelectorAll('#algo [data-val]').forEach(el => { const q = at[el.dataset.val]; el.innerHTML = q ? fmtVals(q) : ''; if (q) shown++; });
    const left = blk.flat.filter(s => !at[s.id]).length;
    $('valbar').innerHTML = `<b>Numbers of your image</b> at ${esc(r.point.label)}, x ${Math.round(r.point.x)}, y ${Math.round(r.point.y)} px in the photo. They are the blue lines below. ${shown ? '' : 'This block gives no map, so there is nothing to show. '}${deep ? (left ? `${left} step${left > 1 ? 's have' : ' has'} no numbers: the model file does not name ${left > 1 ? 'them' : 'it'}, or ${left > 1 ? 'they are' : 'it is'} not a map. ` : '') : left ? '<div class="row"><button data-act="algodeep" style="flex:1">Show the numbers at every step</button></div>' : ''}<span class="dim">To use another place, choose another defect in the Image tab.</span>`;
  } catch (e) { if (id === valSeq && $('valbar')) $('valbar').innerHTML = `<span class="dim">No numbers: ${esc(e.message)}</span>`; }
}
