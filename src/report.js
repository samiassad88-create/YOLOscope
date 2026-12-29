/* One report in two formats, LaTeX and Markdown, written from the same list of parts. No DOM.
   Text may hold math between dollar signs. Everything else is escaped for each format. */
const Report = (() => {
const UNI = { '±': '$\\pm$', '×': '$\\times$', '−': '$-$', '–': '--', '—': '---', '→': '$\\rightarrow$', '≥': '$\\geq$', '≤': '$\\leq$', '…': '\\ldots{}', '·': '$\\cdot$', '²': '$^2$', '°': '$^\\circ$', '“': '``', '”': "''", '‘': '`', '’': "'", '\u00a0': '~' };
const plainTex = s => String(s).replace(/[\\&%#_{}~^]|[^\x00-\x7e]/g, c => ({ '\\': '\\textbackslash{}', '~': '\\textasciitilde{}', '^': '\\textasciicircum{}' })[c] || (/[&%#_{}]/.test(c) ? '\\' + c : UNI[c] ?? (c.charCodeAt(0) < 0x180 ? c : '?')));
const tx = s => String(s ?? '').split('$').map((p, i) => i % 2 ? `$${p}$` : plainTex(p)).join('');
const plainMd = s => String(s).replace(/([*<>])/g, c => ({ '*': '\\*', '<': '&lt;', '>': '&gt;' })[c]).replace(/(^|\s)_/g, '$1\\_');
const md = s => String(s ?? '').split('$').map((p, i) => i % 2 ? `$${p}$` : plainMd(p)).join(''), cellMd = s => md(s).replace(/\|/g, '\\|').replace(/\n/g, ' ');
const wordy = v => /[A-Za-z]{4,}/.test(String(v)), aligns = t => t.head.map((_, k) => k === 0 || t.rows.some(r => wordy(r[k])) ? 'l' : 'r').join('');
const breaks = e => e.replace(/,\\, /g, ',\\,\\allowbreak ');

function tableTex(t) {
  const al = aligns(t), head = t.head.map(tx).join(' & ') + ' \\\\', rows = t.rows.map(r => r.map(tx).join(' & ') + ' \\\\').join('\n'), width = t.head.reduce((s, h, k) => s + Math.max(String(h).length, ...t.rows.map(r => String(r[k]).length)) + 2, 0);
  if (t.rows.length > 45) return `{\\small\n\\begin{longtable}{@{}${al}@{}}\n\\caption{${tx(t.caption)}}\\label{tab:${t.id}}\\\\\n\\toprule\n${head}\n\\midrule\n\\endfirsthead\n\\toprule\n${head}\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n${rows}\n\\end{longtable}}\n`;
  const tab = `\\begin{tabular}{@{}${al}@{}}\n\\toprule\n${head}\n\\midrule\n${rows}\n\\bottomrule\n\\end{tabular}`;
  return `\\begin{table}[H]\n\\centering\\small\n\\caption{${tx(t.caption)}}\\label{tab:${t.id}}\n${width > 100 ? `\\resizebox{\\linewidth}{!}{%\n${tab}}` : tab}\n\\end{table}\n`;
}
const tableMd = t => `**Table: ${md(t.caption)}**\n\n| ${t.head.map(cellMd).join(' | ')} |\n|${[...aligns(t)].map(a => a === 'l' ? ' :--- ' : ' ---: ').join('|')}|\n${t.rows.map(r => `| ${r.map(cellMd).join(' | ')} |`).join('\n')}\n`;
/* "16\text{ bins}" in a note becomes "$16$ bins", so that a long note can break over lines. Only where the words are not inside braces. */
function pieces(h) {
  const out = [], re = /\\text\{((?:[^{}\\]|\\.)*)\}/g; let last = 0, m, depth = 0, ok = true;
  for (let k = 0; k < h.length; k++) { if (h.startsWith('\\text{', k) && depth) ok = false; if (h[k] === '\\') { k++; continue; } if (h[k] === '{') depth++; else if (h[k] === '}') depth--; }
  if (!ok || !h.includes('\\text{')) return [[h, true]];
  while ((m = re.exec(h))) { const math = h.slice(last, m.index).trim(); if (math) out.push([math, true]); out.push([m[1], false]); last = re.lastIndex; } const tail = h.slice(last).trim(); if (tail) out.push([tail, true]); return out;
}
const hereTex = h => pieces(h).map(([t, math]) => math ? `$${t}$` : t).join(''), hereMd = h => pieces(h).map(([t, math]) => math ? `$${t}$` : plainMd(t.replace(/\\([&%#_{}$])/g, '$1'))).join('');
const notes = (r, text, here) => [r.text ? text(r.text) + (r.here?.length ? ';' : '') : '', ...(r.here || []).map((h, k, a) => here(h) + (k < a.length - 1 ? ';' : ''))].filter(Boolean).join(' ');
const note = r => notes(r, tx, hereTex), noteMd = r => notes(r, plainMd, hereMd);
function stepsTex(s) {
  const head = `${tx(s.head[0])} & ${tx(s.head[1])} & ${tx(s.head[2])} \\\\`, rows = s.rows.map(r => r.group ? `\\multicolumn{3}{@{}p{0.94\\linewidth}@{}}{\\hspace{${(r.depth || 0) * .8}em}\\emph{${tx(r.group)}}${r.eq ? ` $${breaks(r.eq)}$` : ''}} \\\\` : `${tx(r.k)} & ${r.depth ? `\\hspace{${r.depth * .8}em}` : ''}$${breaks(r.eq)}$ & ${note(r)} \\\\`).join('\n');
  return `{\\small\n\\begin{longtable}{@{}r@{\\hspace{1em}}>{\\raggedright\\arraybackslash}p{0.40\\linewidth}@{\\hspace{1em}}>{\\raggedright\\arraybackslash}p{0.47\\linewidth}@{}}\n\\caption{${tx(s.caption)}}\\label{tab:${s.id}}\\\\\n\\toprule\n${head}\n\\midrule\n\\endfirsthead\n\\toprule\n${head}\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n${rows}\n\\end{longtable}}\n`;
}
const stepsMd = s => `**Table: ${md(s.caption)}**\n\n| ${s.head.map(cellMd).join(' | ')} |\n| ---: | :--- | :--- |\n${s.rows.map(r => r.group ? `| | *${plainMd(r.group)}* ${r.eq ? `$${r.eq}$` : ''} | |` : `| ${r.k} | $${r.eq}$ | ${noteMd(r).replace(/\|/g, '\\|')} |`).join('\n')}\n`;

/* doc: { title, subtitle, date, parts }. Returns the files as [name, text] pairs. */
function latex(doc) {
  const out = [], files = [];
  for (const p of doc.parts) {
    if (p.h) out.push(`\n\\${['section', 'subsection', 'subsubsection'][p.h - 1]}{${tx(p.t)}}\n`);
    else if (p.p) out.push(tx(p.p) + '\n');
    else if (p.list) out.push(`\\begin{itemize}\n${p.list.map(t => `\\item ${tx(t)}`).join('\n')}\n\\end{itemize}\n`);
    else if (p.eq) out.push(`\\[\n${p.eq}\n\\]\n`);
    else if (p.rules) out.push(p.rules.map(r => `\\textbf{${tx(r.name)}.}${r.text ? ' ' + tx(r.text) : ''}\n\\[\n${r.tex}\n\\]`).join('\n') + '\n');
    else if (p.table) { files.push([`tables/${p.table.id}.tex`, tableTex(p.table)]); out.push(`\\input{tables/${p.table.id}}\n`); }
    else if (p.steps) { files.push([`tables/${p.steps.id}.tex`, stepsTex(p.steps)]); out.push(`\\input{tables/${p.steps.id}}\n`); }
    else if (p.fig) out.push(`\\begin{figure}[H]\n\\centering\n\\includegraphics[width=${p.fig.width || 1}\\linewidth,height=0.72\\textheight,keepaspectratio]{${p.fig.file}}\n\\caption{${tx(p.fig.caption)}}\\label{fig:${p.fig.id}}\n\\end{figure}\n`);
  }
  const pre = `% Written by YOLOscope (https://doi.org/10.5281/zenodo.25767726). Compile with pdflatex, twice, or upload the whole folder to Overleaf.
\\documentclass[11pt,a4paper]{article}
\\usepackage[utf8]{inputenc}
\\usepackage[T1]{fontenc}
\\usepackage{textcomp}
\\usepackage[margin=22mm]{geometry}
\\usepackage{amsmath,amssymb}
\\usepackage{graphicx}
\\usepackage{booktabs,longtable,array}
\\usepackage{float}
\\usepackage[font=small,labelfont=bf]{caption}
\\usepackage[hidelinks]{hyperref}
\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{6pt}
\\setlength{\\emergencystretch}{3em}
\\title{${tx(doc.title)}}
\\author{${tx(doc.subtitle)}}
\\date{${tx(doc.date)}}
\\begin{document}
\\maketitle
\\tableofcontents
\\clearpage
`;
  return [['report.tex', pre + out.join('\n') + '\n\\end{document}\n'], ...files];
}
function markdown(doc) {
  const out = [`# ${md(doc.title)}\n`, `${md(doc.subtitle)}, ${md(doc.date)}\n`];
  for (const p of doc.parts) {
    if (p.h) out.push(`\n${'#'.repeat(p.h + 1)} ${md(p.t)}\n`);
    else if (p.p) out.push(md(p.p) + '\n');
    else if (p.list) out.push(p.list.map(t => `- ${md(t)}`).join('\n') + '\n');
    else if (p.eq) out.push(`$$\n${p.eq}\n$$\n`);
    else if (p.rules) out.push(p.rules.map(r => `**${plainMd(r.name)}.**${r.text ? ' ' + md(r.text) : ''}\n\n$$\n${r.tex}\n$$\n`).join('\n'));
    else if (p.table) out.push(tableMd(p.table));
    else if (p.steps) out.push(stepsMd(p.steps));
    else if (p.fig) out.push(`![${p.fig.id.replace(/-/g, ' ')}](${p.fig.file})\n\n**Figure: ${md(p.fig.caption)}**\n`);
  }
  return out.join('\n');
}
/* The steps of one block as rows. Repeated units are written once. */
function stepRows(blk) {
  const rows = blk.inputs.map(x => ({ k: 'in', eq: `${x.sym} \\in ${Algo.R(x.shape)}`, text: x.title }));
  const walk = (L, depth) => L.forEach(s => {
    if (!s.group) return rows.push({ k: s.n, depth, eq: `${s.lhs} = ${s.rhs}`, text: `${s.title}, output ${s.out.join(' × ')}`, here: s.here });
    const label = `${s.title}${s.of > 1 ? `, ${s.rep} of ${s.of}` : ''} (${Math.round(s.p).toLocaleString('en-US')} parameters)`;
    if (s.rep > 1) return rows.push({ group: `${label}: the same steps as the first, with its own weights.`, eq: `${s.lhs} = ${s.rhs}`, depth });
    rows.push({ group: `${label}:`, eq: `${s.lhs} = ${s.rhs}`, depth }); walk(s.kids, depth + 1); });
  walk(blk.steps, 0); rows.push({ k: 'out', eq: `y \\in ${Algo.R(blk.out)}`, text: `${Math.round(blk.params).toLocaleString('en-US')} parameters in this block` }); return rows;
}
return { latex, markdown, stepRows, tx, md };
})();
