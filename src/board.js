/* A drawn practice board with six labelled defect types. It is an illustration, not a photograph of a real PCB. */
const DEFECTS = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper'];
function drawBoard(x, W, H, seed = 7, wanted = 9) {
  let a = seed * 7919 >>> 0; const R = () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const r = (lo, hi) => lo + R() * (hi - lo), pick = l => l[Math.floor(R() * l.length)], hue = r(-14, 14), li = r(-3, 4);
  const mask = `hsl(${152 + hue} 68% ${19 + li}%)`, cu = `hsl(${150 + hue} 52% ${36 + li}%)`, pad = `hsl(43 ${r(45, 62)}% ${r(58, 68)}%)`, hole = '#0d1512', silk = '#dfe9e0';
  x.fillStyle = mask; x.fillRect(0, 0, W, H);
  const C = 320, slots = {}, labels = []; DEFECTS.forEach(d => slots[d] = []); x.lineCap = 'round'; x.lineJoin = 'round';
  const disc = (X, Y, rr, c) => { x.fillStyle = c; x.beginPath(); x.arc(X, Y, rr, 0, 7); x.fill(); };
  const line = (p, w, c = cu) => { x.strokeStyle = c; x.lineWidth = w; x.beginPath(); p.forEach(([X, Y], i) => i ? x.lineTo(X, Y) : x.moveTo(X, Y)); x.stroke(); };
  for (let cy = 0; cy + C <= H + 1; cy += C) for (let cx = 0; cx + C <= W + 1; cx += C) {
    const type = pick(['bus', 'bus', 'pads', 'chip', 'bus']), v = R() < .5, P = (s, t) => v ? [cx + t, cy + s] : [cx + s, cy + t];
    if (type === 'bus') {
      const n = 4 + Math.floor(R() * 4), pitch = r(34, 42), w = r(12, 17), top = (C - (n - 1) * pitch) / 2, jog = R() < .5 ? 0 : r(-26, 26), jx = r(120, 200);
      for (let i = 0; i < n; i++) {
        const t = top + i * pitch; line([P(6, t), P(jx, t), P(jx + Math.abs(jog), t + jog), P(C - 6, t + jog)], w);
        if (R() < .35) { const q = P(6, t); disc(...q, 15, cu); disc(...q, 6, hole); }
        const s = r(36, jx - 30), e = r(jx + Math.abs(jog) + 30, C - 40), one = R() < .5, S = one ? s : e, T = one ? t : t + jog;
        const slot = { c: P(S, T), v, w, pitch }; for (const d of ['mouse_bite', 'open_circuit', 'spur']) slots[d].push(slot); if (i < n - 1) slots.short.push({ ...slot, c: P(S, T + pitch / 2) });
      }
    } else if (type === 'pads') {
      const n = 3 + Math.floor(R() * 2), g = C / (n + .4), rad = r(22, 28);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const X = cx + g * (i + .7), Y = cy + g * (j + .7); if (j < n - 1 && R() < .4) line([[X, Y], [X, Y + g]], 13); slots.missing_hole.push({ c: [X, Y], rad }); disc(X, Y, rad + 3, cu); disc(X, Y, rad, pad); disc(X, Y, rad * .46, hole); if (i < n - 1 && j < n - 1) slots.spurious_copper.push({ c: [X + g / 2, Y + g / 2] }); }
    } else {
      const n = 6, g = 38, y0 = (C - (n - 1) * g) / 2; x.strokeStyle = silk; x.lineWidth = 4; x.strokeRect(cx + 112, cy + y0 - 26, 96, (n - 1) * g + 52); disc(cx + 128, cy + y0 - 8, 5, silk);
      for (let i = 0; i < n; i++) for (const s of [0, 1]) { const X = cx + (s ? 214 : 60), Y = cy + y0 + i * g; line([[s ? X + 40 : X, Y + 10], [s ? cx + C - 6 : cx + 6, Y + 10]], 11); x.fillStyle = pad; x.fillRect(X, Y, 46, 20); }
      x.fillStyle = silk; x.font = '700 26px Arial'; x.fillText('U' + (1 + Math.floor(R() * 40)), cx + 138, cy + C - 10); slots.spurious_copper.push({ c: [cx + 160, cy + 160] });
    }
  }
  const used = [], free = c => used.every(u => Math.hypot(u[0] - c[0], u[1] - c[1]) > 90);
  for (let k = 0, tries = 0; k < wanted && tries < 900; tries++) {
    const cls = k < 6 ? k : Math.floor(R() * 6), name = DEFECTS[cls], s = pick(slots[name] || []); if (!s || !free(s.c) || s.c[0] < 40 || s.c[1] < 40 || s.c[0] > W - 40 || s.c[1] > H - 40) continue;
    const [X, Y] = s.c; let bw = 40, bh = 40; const D = (dx, dy) => s.v ? [X + dy, Y + dx] : [X + dx, Y + dy], side = R() < .5 ? 1 : -1;
    if (name === 'missing_hole') { disc(X, Y, s.rad * .6, pad); bw = bh = s.rad * 2 + 8; }
    else if (name === 'mouse_bite') { const q = r(6, 9), c = D(0, side * s.w * .5); disc(...c, q, mask); disc(...D(q * .9, side * s.w * .52), q * .7, mask); bw = bh = 34; }
    else if (name === 'open_circuit') { const q = r(10, 18); line([D(-q / 2, 0), D(q / 2, 0)], s.w + 5, mask); bw = s.v ? 32 : 34 + q; bh = s.v ? 34 + q : 32; }
    else if (name === 'short') { line([D(-3, -s.pitch / 2), D(r(-4, 4), 0), D(3, s.pitch / 2)], r(8, 13)); bw = s.v ? s.pitch + 20 : 34; bh = s.v ? 34 : s.pitch + 20; }
    else if (name === 'spur') { const l = r(9, 13); line([D(0, side * s.w * .3), D(r(-4, 4), side * (s.w * .5 + l))], r(6, 9)); bw = bh = 38; }
    else { x.fillStyle = cu; x.beginPath(); const q = r(11, 18); for (let i = 0; i < 9; i++) { const t = i / 9 * 6.283, rr = q * r(.7, 1.15); x.lineTo(X + Math.cos(t) * rr, Y + Math.sin(t) * rr); } x.closePath(); x.fill(); bw = bh = q * 2 + 12; }
    let ox = 0, oy = 0; if (name === 'mouse_bite' || name === 'spur') [ox, oy] = s.v ? [side * 9, 0] : [0, side * 9];
    used.push(s.c); labels.push({ cls, x: (X + ox) / W, y: (Y + oy) / H, w: bw / W, h: bh / H }); k++;
  }
  const g = x.createRadialGradient(W * r(.2, .8), H * r(.2, .8), 0, W / 2, H / 2, W * .8); g.addColorStop(0, 'rgba(255,255,255,.10)'); g.addColorStop(1, 'rgba(0,0,0,.18)'); x.fillStyle = g; x.fillRect(0, 0, W, H);
  return labels;
}
