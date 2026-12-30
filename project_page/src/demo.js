{
const $ = id => document.getElementById(id), D = JSON.parse($('data').textContent), F = JSON.parse($('figures').textContent), UM = Core.RB_UM;
D.targets = D.sources = D.arrays;                          // every array can be the target; the others are its library
const SIZE = D.arrays.length, LIB = D.arrays.map((_, j) => j), others = () => LIB.filter(j => j !== S.target), PI = ['π', '2π', '3π'], NAMES = ['1pi', '2pi', '3pi'];
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, wait = ms => new Promise(r => setTimeout(r, calm ? 0 : ms)), pause = () => new Promise(r => setTimeout(r));
const LOSS = new Int16Array(Uint8Array.from(atob(D.loss), c => c.charCodeAt(0)).buffer), loss = (T, i, j) => LOSS[((T - 1) * SIZE + i) * SIZE + j] / 1e4;
const nice = f => f.replace(/_/g, ' ').replace('displaced lattice', 'displaced lattice');
const METHODS = {
  D0: ['Optimal transport of environments, D₀', 'The method of the paper. Compares the six-atom surroundings of every atom.', 'D₀'],
  FGW: ['Fused Gromov–Wasserstein (FGW)', 'Local and global at once: one transport plan pays both the cost between the surroundings of two atoms, as in D₀, and the mismatch of their couplings to all other atoms, as in GW, with equal weights.', 'FGW'],
  GW: ['Gromov–Wasserstein (GW)', 'Transport between whole interaction graphs: a match is good if all pairs of atoms keep their coupling. Not convex, so the best of many starting plans is taken.', 'GW'],
  W1: ['Transport of degrees, W₁', 'Transport between the degrees of the atoms, a degree being the sum of the couplings of an atom. It knows how crowded each atom is, not how its neighbors are placed.', 'W₁'],
  two: ['Two numbers', 'Differences in mean degree and in mean nearest-neighbor distance, scaled and added. No matching of atoms.', 'difference'],
  fixed: ['Fixed list (ignores the target)', 'The same three pulses for every target, chosen on the exploration half for the lowest mean loss. The first one is the generic pulse.', ''],
  best: ['Lowest loss in the library (hindsight)', 'The three pulses that turn out best when every stored pulse is tried on the target. Not a method: it shows what the library could give.', 'loss'],
};
const mS = D.sources.map(s => Core.matrices(s.p)), envS = [];
const S = { target: 0, pos: null, m: null, edited: false, turns: 2, method: 'D0', found: [], sel: -1, ot: null, shown: null, pair: null, t: .5, own: null, viaSel: null, drive: 'own',
  blockade: 'off', focus: null, edges: 'near', edit: 'off', hkind: 'V', yaw: -.55, pitch: .62, zoom: 1, sep: 0, hover: null, job: 0, simJob: 0, otJob: 0 };
const css = {}; const colours = () => { const c = getComputedStyle(document.documentElement), probe = document.createElement('span'); document.body.append(probe);
  for (const k of ['bg', 'ink', 'soft', 'rule', 'tint', 'tgt', 'src', 'ot', 'on']) { probe.style.color = `var(--${k})`; css[k] = getComputedStyle(probe).color.match(/[\d.]+/g).slice(0, 3).map(Number); } probe.remove(); };
const col = (k, a = 1) => `rgba(${css[k].join(',')},${a})`, blend = (a, b, x) => `rgb(${css[a].map((v, i) => Math.round(v + x * (css[b][i] - v))).join(',')})`;
const pct = x => `${(100 * x).toFixed(1)}%`, minus = s => s.replace('-', '−'), mhz = v => v >= 9.95 ? v.toFixed(0) : v >= .995 ? v.toFixed(1) : v >= .005 ? v.toFixed(2) : '<0.01';

function seg(id, items, get, set) {
  const e = $(id); e.innerHTML = items.map(([k, l]) => `<button type="button" data-k="${k}">${l}</button>`).join('');
  const show = () => e.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(get()) === b.dataset.k));
  e.onclick = ev => { const b = ev.target.closest('button'); if (b) { set(b.dataset.k); show(); } }; show(); return show;
}

// ---------------------------------------------------------------- the 3D view
const view = $('view'), RB = () => S.blockade === 'max' ? UM : UM * Math.pow(Math.max(Core.omega(pulse(), S.t), .02), -1 / 6);
const pulse = () => S.drive === 'found' && S.sel >= 0 ? D.sources[S.found[S.sel].j].u[S.turns - 1] : D.targets[S.target].u[S.turns - 1];
const middle = pos => [0, 1].map(k => pos.reduce((a, p) => a + p[k], 0) / pos.length), um = (pos, c = middle(pos)) => { return pos.map(p => [(p[0] - c[0]) * UM, (p[1] - c[1]) * UM]); };
function fit(cv) { const r = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) { cv.width = Math.round(w * r); cv.height = Math.round(h * r); } const g = cv.getContext('2d'); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); return [g, w, h]; }
function camera(w, h, R, gap, zoom, lift = 0) {
  const cy = Math.cos(S.yaw), sy = Math.sin(S.yaw), sp = Math.sin(S.pitch), cp = Math.cos(S.pitch), far = 9 * (R + gap);
  const k = zoom * Math.min(w * .5 / (R * 1.22 + (gap || R > 8 ? 3 : 1)), h * .5 / ((R * 1.25 + 2.5) * sp + gap * .5 * cp + 3));
  const to = (x, y, z) => { const X = cy * x - sy * y, Y = sy * x + cy * y, d = Y * cp - z * sp, f = far / (far + d); return [w / 2 + X * k * f, h / 2 + lift - (Y * sp + z * cp) * k * f, d, k * f]; };
  const back = (px, py, z) => { let x = 0, y = 0; for (let i = 0; i < 12; i++) { const f = to(x, y, z)[3], X = (px - w / 2) / f, Y = (-(py - h / 2 - lift) / f - z * cp) / Math.max(sp, .15); x = cy * X + sy * Y; y = -sy * X + cy * Y; } return [x, y]; };
  return { to, back, k };
}
const reachOf = pts => Math.max(...pts.map(p => Math.hypot(p[0], p[1])));
function line(g, a, b) { g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); }
function ground(g, c, L, z, labels, key) {
  g.lineWidth = 1; const a = [[-L, -L], [L, -L], [L, L], [-L, L]].map(p => c.to(p[0], p[1], z));
  g.fillStyle = col(key, .045); g.beginPath(); a.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](p[0], p[1])); g.fill(); g.strokeStyle = col('soft', .2);
  for (let v = -L; v <= L + .1; v += 5) { line(g, c.to(v, -L, z), c.to(v, L, z)); line(g, c.to(-L, v, z), c.to(L, v, z)); }
  if (!labels) return;
  const low = (p, q) => c.to(...p, z)[1] >= c.to(...q, z)[1], sy = low([0, -L], [0, L]) ? -1 : 1, sx = low([-L, 0], [L, 0]) ? -1 : 1, off = 2.1;
  g.fillStyle = col('soft'); g.font = '14px "Times New Roman",Tinos,serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.strokeStyle = col('soft', .8);
  for (let v = -L; v <= L + .1; v += L > 20 ? 10 : 5) {
    const last = v > L - .1; let p = c.to(v, sy * (L + off), z); g.fillText(last ? `${v + L} µm` : v + L, p[0], p[1]); line(g, c.to(v, sy * L, z), c.to(v, sy * (L + .7), z));
    p = c.to(sx * (L + off), v, z); g.fillText(last ? `${v + L} µm` : v + L, p[0], p[1]); line(g, c.to(sx * L, v, z), c.to(sx * (L + .7), v, z));
  }
}
/* one array: discs, interactions, atoms. picks collects what the pointer can find. */
function atoms(g, c, pts, m, z, o) {
  const P = pts.map(p => c.to(p[0], p[1], z)), key = o.key, bright = o.bright;
  const F = o.focus ?? -1; if (o.radius && o.part !== 'atoms') pts.forEach((p, i) => { if (F >= 0 && i !== F) return;
    const q = P[i], r = o.radius * q[3], f = g.createRadialGradient(q[0] - r * .3, q[1] - r * .35, r * .1, q[0], q[1], r); f.addColorStop(0, col(key, F >= 0 ? .01 : .015)); f.addColorStop(1, col(key, F >= 0 ? .05 : .1));
    g.fillStyle = f; g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.fill(); g.lineWidth = 1; g.strokeStyle = col(key, .28); g.stroke();
    g.strokeStyle = col(key, .65); g.setLineDash([4, 4]); g.beginPath(); for (let k = 0; k <= 48; k++) { const a = k * Math.PI / 24, e = c.to(p[0] + o.radius * Math.cos(a), p[1] + o.radius * Math.sin(a), z); g[k ? 'lineTo' : 'moveTo'](e[0], e[1]); } if (F >= 0) { g.fillStyle = col(key, .2); g.fill(); g.setLineDash([]); g.lineWidth = 2.5; g.strokeStyle = col(key); } g.stroke(); g.setLineDash([]);
  });
  if (o.part !== 'atoms') for (let i = 0; i < m.n; i++) for (let j = i + 1; j < m.n; j++) {
    const r = m.R[i][j], near = r <= 1 + 1e-9, mine = F >= 0 && (i === F || j === F) && r * UM < o.radius; if (!near && !o.all && !mine) continue;
    const hot = S.hover && S.hover.kind === 'edge' && S.hover.key === key && S.hover.i === i && S.hover.j === j, dim = F >= 0 ? !mine : bright && !(bright.includes(i) && bright.includes(j));
    g.lineWidth = hot || mine ? 5 : Math.max(.8, 4.2 * m.K[i][j]) * (o.small ? .6 : 1); g.strokeStyle = hot ? col('ink') : col(key, (mine ? 1 : dim ? .13 : near ? .62 : .28));
    line(g, P[i], P[j]); if (o.picks && (near || m.K[i][j] > .002)) o.picks.push({ kind: 'edge', key, i, j, a: P[i], b: P[j], m });
  }
  if (o.part !== 'lines') [...P.keys()].sort((a, b) => P[b][2] - P[a][2]).forEach(i => {
    const q = P[i], r = Math.max(o.small ? 4 : 8, 1.05 * q[3]), e = o.excite ? o.excite[i] : 0, dim = bright && !bright.includes(i); g.globalAlpha = dim ? (F >= 0 || o.faint ? .22 : .35) : 1;
    g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.fillStyle = o.key === 'src' ? blend('bg', key, .3) : blend('bg', key, .65 * Math.min(1, e)); g.fill();
    const s = g.createRadialGradient(q[0] - r * .35, q[1] - r * .4, 0, q[0], q[1], r * 1.05); s.addColorStop(0, 'rgba(255,255,255,.3)'); s.addColorStop(.45, 'rgba(255,255,255,0)'); s.addColorStop(1, 'rgba(0,0,0,.08)'); g.fillStyle = s; g.fill();
    g.lineWidth = o.centre === i ? 4 : 1.6; g.strokeStyle = o.centre === i ? col('ot') : col(key); g.stroke();
    if (!o.small) { g.fillStyle = col('ink'); g.font = `600 ${Math.max(12, Math.min(17, r * 1.05))}px "Times New Roman",Tinos,serif`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(i + 1, q[0], q[1] + .5); }
    g.globalAlpha = 1; if (o.picks) o.picks.push({ kind: 'atom', key, i, at: q, r, m });
  });
  return P;
}
/* atoms inside the blockade radius of atom i, and what the picture and the note say about them */
const inside = i => [...S.m.R[i].keys()].filter(j => j !== i && S.m.R[i][j] * UM < RB()).sort((a, b) => S.m.R[i][a] - S.m.R[i][b]);
function marks(g, A, i) { if (i < 0) return; g.font = '600 15px "Times New Roman",Tinos,serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  inside(i).forEach(j => { const u = A[j][0] - A[i][0], v = A[j][1] - A[i][1], h = Math.hypot(u, v) || 1, t = `${mhz(Core.V(S.m.R[i][j]))} MHz`, w = g.measureText(t).width + 10, s = Math.max(9, 1.05 * A[j][3]) + 6 + Math.min(w / 2 / (Math.abs(u / h) || 1e-9), 11 / (Math.abs(v / h) || 1e-9)), x = A[j][0] + u / h * s, y = A[j][1] + v / h * s; g.fillStyle = col('tgt'); g.fillRect(x - w / 2, y - 11, w, 22); g.fillStyle = col('on'); g.fillText(t, x, y + 1); }); }
function focusNote() { const e = $('focusnote'), open = e.querySelector('details')?.open; focusText(e); const d = e.querySelector('details'); if (d && open) d.open = true; }
function focusText(e) {
  const i = S.focus; $('linknote').hidden = S.blockade !== 'off'; if (S.blockade === 'off') { e.innerHTML = ''; return; }
  const why = '<details><summary>Why is the radius larger when Ω is small?</summary><p>The interaction between two atoms does not change: V = C₆/r⁶ depends only on their distance. The radius is where V equals the drive, R<sub>b</sub> = (C₆/Ω)<sup>1/6</sup>. A strong drive can overcome the energy shift of a neighbor unless that neighbor is close. A weak drive is stopped by a much smaller shift, so atoms farther away already block it.</p><p>The change is slow because of the sixth root: half the Ω gives a radius only 12% larger. The formula assumes a laser near resonance, so with a large Δ it is only a guide, and near Ω = 0 it loses its meaning, since nothing is being excited. A larger radius late in the pulse does not undo excitations made earlier.</p></details>';
  if (i === null) { e.innerHTML = '<p><b>Blockade radius.</b> All spheres are shown. Click a target atom to see only the atoms inside its sphere.</p>' + why; return; }
  const near = inside(i), om = S.blockade === 'max' ? 1 : Core.omega(pulse(), S.t), sim = S.drive === 'found' ? S.viaSel : S.own, out = [...S.m.R[i].keys()].filter(j => j !== i && !near.includes(j)), far = out.length ? Math.max(...out.map(j => Core.V(S.m.R[i][j]))) : 0, p = x => `${(100 * x).toFixed(1)}%`;
  e.innerHTML = `<p><b>Atom ${i + 1} has ${near.length || 'no'} atom${near.length === 1 ? '' : 's'} inside its blockade radius of ${RB().toFixed(1)} µm${om < .02 ? ' (the drive is almost off; the radius is cut here)' : ''}.</b> These are the atoms within the ring. There the interaction V is larger than the drive (Ω/2π = ${om.toFixed(2)} MHz), which suppresses exciting both: strongly for close atoms, weakly near the ring.${out.length ? ` The other ${out.length} also interact with it, but more weakly: at most ${mhz(far)} MHz.` : ''}</p>` +
    (near.length ? `<div class="scroll"><table><thead><tr><th>With atom</th><th>Distance</th><th>V/2π</th><th>Both excited at the end</th><th>If independent</th></tr></thead><tbody>${near.map(j => { const a = sim && sim.excite[sim.steps]; return `<tr><td>${j + 1}</td><td>${(S.m.R[i][j] * UM).toFixed(1)} µm</td><td>${mhz(Core.V(S.m.R[i][j]))} MHz</td><td>${sim ? p(sim.both[i][j]) : '…'}</td><td>${sim ? p(a[i] * a[j]) : '…'}</td></tr>`; }).join('')}</tbody></table></div>` : '') + '<p class="note">The last two columns are from the simulation of the whole pulse: how often both atoms end up excited, and how often they would if they ignored each other. Click another atom to compare, or an empty spot to show all spheres. The stored array is hidden while the blockade is shown.</p>' + why;
}
const busiest = () => { const c = S.m.R.map((_, i) => inside(i).length); return c.indexOf(Math.max(...c)); };
let picks = [], cam = null, dirty = false;
const redraw = () => { if (!dirty) { dirty = true; requestAnimationFrame(() => { dirty = false; draw(); }); } };
function draw() {
  const [g, w, h] = fit(view), T = um(S.pos, S.frame ? S.frame.c : undefined), sel = S.sel >= 0 && S.blockade === 'off' ? S.found[S.sel] : null, src = sel && um(S.src, S.frame ? S.frame.c : middle(S.pos)), R = Math.max(reachOf(T), src ? reachOf(src) : 0), L = S.frame ? S.frame.L : 5 * Math.ceil((R + 1) / 5);
  const gap = S.frame ? S.frame.gap : sel ? S.sep * Math.max(13, R * 1.05) : 0, c = cam = camera(w, h, L, gap, S.zoom, 12); picks = []; cam.L = L; cam.gap = gap;
  const sim = S.drive === 'found' ? S.viaSel : S.own, ex = sim && sim.excite[Math.round(S.t * sim.steps)], focus = S.blockade !== 'off' && S.focus !== null ? S.focus : -1, pair = focus < 0 && S.pair && S.lens === 'D0' && S.ot && S.ot.pair ? S.ot.pair[S.pair[0]][S.pair[1]] : null;
  const radius = S.blockade === 'off' ? 0 : RB(), all = S.edges === 'all', zt = -gap / 2, zs = gap / 2; cam.zt = zt;
  ground(g, c, L, zt, true, 'tgt');
  const O = { key: 'tgt', radius, all, excite: ex, picks, focus, bright: focus >= 0 ? [focus, ...inside(focus)] : pair && pair.a, centre: focus >= 0 ? focus : S.pair ? S.pair[0] : -1 }, A = atoms(g, c, T, S.m, zt, { ...O, part: 'lines' });
  if (!sel || S.sep < .02) { atoms(g, c, T, S.m, zt, { ...O, part: 'atoms' }); marks(g, A, focus); return minis(); }
  const Bp = src.map(p => c.to(p[0], p[1], zs)); if (S.sep > .5) ground(g, c, L, zs, false, 'src');
  const tags = [], hv = S.hover; if (S.shown) {
    const big = 1 / Math.max(S.m.n, sel.m.n);
    S.shown.forEach((row, i) => row.forEach((f, j) => { if (f < 1e-9) return;
      const on = focus < 0 && S.pair && S.pair[0] === i && S.pair[1] === j, a = A[i], b = Bp[j], point = focus < 0 && hv && (hv.kind === 'link' ? hv.i === i && hv.j === j : hv.kind === 'atom' && hv.i === (hv.key === 'tgt' ? i : j)); if (point || (on && !(hv && hv.kind !== 'edge'))) tags.push([a, b, f, hv && hv.key === 'src']); g.strokeStyle = col('ot', focus >= 0 ? .1 : on || point ? 1 : S.pair || (hv && hv.kind !== 'edge') ? .22 : .7); g.lineWidth = Math.max(1, 6 * f / big) + (on ? 2 : 0); line(g, a, b); picks.push({ kind: 'link', i, j, a, b, f }); }));
  }
  if (pair) { g.setLineDash([5, 5]); g.lineWidth = 1.6; g.strokeStyle = col('ink', .75); pair.a.forEach((x, k) => { if (k) line(g, A[x], Bp[pair.b[k]]); }); g.setLineDash([]); }
  atoms(g, c, T, S.m, zt, { ...O, part: 'atoms' });
  atoms(g, c, src, sel.m, zs, { key: 'src', radius: 0, all, picks, bright: focus >= 0 ? [] : pair && pair.b, faint: focus >= 0, centre: focus < 0 && S.pair ? S.pair[1] : -1 });
  marks(g, A, focus);
  g.font = '600 15px "Times New Roman",Tinos,serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  tags.forEach(([a, b, f, up], k) => { const x = tags.length > 1 ? (up ? .35 : .65) + .09 * (k % 3 - 1) : .5, px = a[0] + x * (b[0] - a[0]), py = a[1] + x * (b[1] - a[1]), t = `${(100 * f).toFixed(1)}%`, w = g.measureText(t).width + 10; g.fillStyle = col('ot'); g.fillRect(px - w / 2, py - 11, w, 22); g.fillStyle = col('on'); g.fillText(t, px, py + 1); });
  minis();
}
function minis() { S.found.forEach((f, k) => { const cv = $(`mini${k}`); if (!cv) return; const [g, w, h] = fit(cv), P = um(D.sources[f.j].p), R = reachOf(P), c = camera(w, h, R + 1, 0, 1); atoms(g, c, P, f.m, 0, { key: 'src', small: true }); }); }

// pointer: rotate, move atoms, find atoms, interactions and links
const tip = $('tip'), say = (text, x, y) => { tip.textContent = text; tip.style.opacity = text ? 1 : 0; if (text) { const w = view.clientWidth; tip.style.transform = `translate(${Math.max(4, Math.min(x + 14, w - tip.offsetWidth - 6))}px,${Math.max(4, y - tip.offsetHeight - 12)}px)`; } };
const near = (p, a, b) => { const x = b[0] - a[0], y = b[1] - a[1], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1))); return Math.hypot(p[0] - a[0] - t * x, p[1] - a[1] - t * y); };
function find(x, y) {
  const a = picks.filter(p => p.kind === 'atom' && Math.hypot(x - p.at[0], y - p.at[1]) < p.r + 3).pop(); if (a) return a;
  let best = null, d = 8; for (const p of picks) if (p.a) { const e = near([x, y], p.a, p.b) + (p.kind === 'edge' && p.m.R[p.i][p.j] > 1 ? 2 : 0); if (e < d) { d = e; best = p; } } return best;
}
const who = key => key === 'tgt' ? 'Target' : 'Stored';
function describe(h) {
  if (!h) return '';
  if (h.kind === 'edge') { const r = h.m.R[h.i][h.j]; return `${who(h.key)} atoms ${h.i + 1} and ${h.j + 1}\ndistance ${(r * UM).toFixed(2)} µm\nV/2π = ${mhz(Core.V(r))} MHz, K = ${h.m.K[h.i][h.j].toFixed(3)}`; }
  if (h.kind === 'link') return `Transport plan, not an interaction\ntarget ${h.i + 1} is matched with stored ${h.j + 1}\nmass ${(100 * h.f).toFixed(1)}% of all, cost ${S.ot.cost[h.i][h.j].toFixed(3)}\nadds ${(h.f * S.ot.cost[h.i][h.j]).toFixed(4)} to ${METHODS[S.lens][2]}`;
  const sim = S.drive === 'found' ? S.viaSel : S.own, e = h.key === 'tgt' && sim ? `\nexcited with probability ${sim.excite[Math.round(S.t * sim.steps)][h.i].toFixed(2)}` : ''; return `${who(h.key)} atom ${h.i + 1}\ndegree ${h.m.degree[h.i].toFixed(2)}${e}`;
}
const spot = e => { const b = view.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
let grab = null; const fingers = new Map();
view.onpointerdown = e => { fingers.set(e.pointerId, spot(e)); const [x, y] = spot(e), h = find(x, y); grab = { x, y, yaw: S.yaw, pitch: S.pitch, zoom: S.zoom, h, moved: false, atom: S.edit === 'on' && h && h.kind === 'atom' && h.key === 'tgt' ? h.i : -1 }; if (fingers.size === 2) { const [a, b] = [...fingers.values()]; grab.span = Math.hypot(a[0] - b[0], a[1] - b[1]); } view.setPointerCapture(e.pointerId); view.classList.add('drag'); };
view.onpointermove = e => {
  const [x, y] = spot(e); if (fingers.has(e.pointerId)) fingers.set(e.pointerId, [x, y]);
  if (!grab) { const h = find(x, y), k = o => o ? `${o.kind}${o.key}${o.i}-${o.j}` : ''; if (k(h) !== k(S.hover)) { S.hover = h; redraw(); } say(describe(h), x, y); return; }
  if (fingers.size === 2) { const [a, b] = [...fingers.values()]; S.zoom = Math.max(.5, Math.min(4, grab.zoom * Math.hypot(a[0] - b[0], a[1] - b[1]) / (grab.span || 1))); return redraw(); }
  if (Math.hypot(x - grab.x, y - grab.y) > 3) grab.moved = true; if (!grab.moved) return; say('');
  if (grab.atom >= 0) return moveAtom(grab.atom, cam.back(x, y, cam.zt));
  S.yaw = grab.yaw + (x - grab.x) * .008; S.pitch = Math.max(.12, Math.min(Math.PI / 2, grab.pitch + (y - grab.y) * .008)); $('top').setAttribute('aria-pressed', S.pitch > 1.56); redraw();
};
view.onpointerup = view.onpointercancel = e => { fingers.delete(e.pointerId); view.classList.remove('drag'); const was = grab; grab = null; if (!was) return;
  if (was.atom >= 0 && was.moved) return settle();
  if (!was.moved) { const h = was.h; if (S.blockade !== 'off' && (!h || (h.kind === 'atom' && h.key === 'tgt'))) { S.focus = h && h.i !== S.focus ? h.i : null; focusNote(); redraw(); } else if (h && h.kind === 'link') choosePair(h.i, h.j); else if (h && h.kind === 'atom' && S.ot) { const row = h.key === 'tgt' ? [...S.ot.plan[h.i]] : S.ot.plan.map(r => r[h.i]), k = row.indexOf(Math.max(...row)); choosePair(...(h.key === 'tgt' ? [h.i, k] : [k, h.i])); } else choosePair(); } };
view.onpointerleave = () => { if (!grab) { S.hover = null; say(''); redraw(); } };
view.addEventListener('wheel', e => { if (!(e.ctrlKey || e.metaKey)) return; e.preventDefault(); zoom(Math.exp(-e.deltaY * .003)); }, { passive: false });
const zoom = f => { S.zoom = Math.max(.5, Math.min(4, S.zoom * f)); redraw(); }; $('in').onclick = () => zoom(1.25); $('out').onclick = () => zoom(.8);
$('top').onclick = () => { S.pitch = S.pitch > 1.56 ? .62 : Math.PI / 2; $('top').setAttribute('aria-pressed', S.pitch > 1.56); redraw(); };
view.onkeydown = e => { const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08] }[e.key]; if (!k) return; e.preventDefault(); S.yaw += k[0]; S.pitch = Math.max(.12, Math.min(Math.PI / 2, S.pitch + k[1])); redraw(); };

// ---------------------------------------------------------------- the target
function setTarget(i) {
  S.target = i; S.edited = false; S.pos = D.targets[i].p.map(p => [...p]); S.m = Core.matrices(S.pos); clear(); S.focus = S.blockade === 'off' ? null : busiest(); title(); dynamics(); panels();
}
function clear() { S.job++; S.otJob++; S.found = []; S.sel = -1; S.ot = S.shown = S.pair = S.viaSel = null; S.sep = 0; S.drive = 'own'; cards(); $('ot').hidden = true; linkNote(); $('bar').hidden = true; $('status').textContent = 'Not searched yet.'; driveButtons(); }
function title() { const t = D.targets[S.target], s = S.sel >= 0 ? D.sources[S.found[S.sel].j] : null, w = $('what'); w.innerHTML = '<b class="t"></b><span></span><b class="s" style="margin-top:6px"></b>'; w.children[0].textContent = `Target: ${nice(t.f)}, ${S.m.n} atoms`; w.children[1].textContent = `${t.id}${S.edited ? ', moved by you' : ''}`; w.children[2].textContent = s ? `Stored: ${nice(s.f)}, ${s.p.length} atoms` : ''; }
function moveAtom(i, p) {
  S.frame ??= { c: middle(S.pos), L: cam.L, gap: cam.gap };                                   // the view holds still while an atom moves
  const c = S.frame.c, q = [p[0] / UM + c[0], p[1] / UM + c[1]];
  if (S.pos.some((o, j) => j !== i && Math.hypot(o[0] - q[0], o[1] - q[1]) < 5 / UM)) return;            // the device keeps atoms 5 um apart
  S.pos[i] = q; S.m = Core.matrices(S.pos); if (!S.edited) { S.edited = true; title(); } S.own = S.viaSel = null; if (S.sel >= 0) { solveOT(false); } ham(); focusNote(); redraw();
}
function settle() { S.frame = null; dynamics(); if (S.found.length) search(S.sel); }

/* run a simulation in slices, so that the page stays responsive */
async function sim(pos, u, turns, alive) { const it = Core.simulate(pos, u, turns); let last = performance.now(), r; while (!(r = it.next()).done) if (performance.now() - last > 12) { await pause(); if (!alive()) return null; last = performance.now(); } return r.value; }
async function dynamics() {
  const id = ++S.simJob, live = () => id === S.simJob, T = S.turns; S.own = null; now();
  const own = await sim(S.pos, D.targets[S.target].u[T - 1], T, live); if (!own) return; S.own = own; now(); redraw();
  if (S.sel < 0) return; const via = await sim(S.pos, D.sources[S.found[S.sel].j].u[T - 1], T, live); if (!via) return; S.viaSel = via; now(); redraw();
}

// ---------------------------------------------------------------- retrieval
function gwStored(m, j) {                                     // 8 starting plans with a fixed seed, so that a target always gets the same answer
  let seed = 1 + j; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  return Math.min(...Core.gwStarts(m, mS[j], null, 8, rnd).map(X => Core.gwFrom(m.K, mS[j].K, X).value));
}
function fgwScore(m, j) {                                     // the same, plus the plan of D0 as a start and the cost between atoms
  let seed = 1 + j; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, M = Core.atomCosts(m, mS[j]);
  return Math.min(...Core.gwStarts(m, mS[j], Core.d0Detail(m, mS[j]).plan, 8, rnd).map(X => Core.gwFrom(m.K, mS[j].K, X, M, .5).value));
}
async function search(keep = -1) {
  const id = ++S.job, live = () => id === S.job, m = S.m, T = S.turns, k = S.method, status = $('status'), bar = $('bar'), started = performance.now();
  if (keep < 0) { S.otJob++; S.sel = -1; S.ot = S.shown = S.pair = S.viaSel = null; S.sep = 0; S.drive = 'own'; S.found = []; cards(); driveButtons(); $('ot').hidden = true; linkNote(); title(); redraw(); }
  bar.hidden = false; const score = new Float64Array(SIZE), lib = others(), envT = k === 'D0' ? Core.environments(m, true) : null; let last = performance.now(), order;
  if (k === 'fixed') order = D.fixed[T - 1].filter(j => j !== S.target).slice(0, 3);
  else {
    for (const [done, j] of lib.entries()) {
      if (k === 'D0') score[j] = Core.d0(envT, envS[j] ??= Core.environments(mS[j], true));
      else if (k === 'FGW') score[j] = fgwScore(m, j);
      else if (k === 'GW') score[j] = S.edited ? Math.min(...Core.gwStarts(m, mS[j], null, 8, Math.random).map(X => Core.gwFrom(m.K, mS[j].K, X).value)) : gwStored(m, j);
      else if (k === 'W1') score[j] = Core.w1(m, mS[j]).value; else if (k === 'two') score[j] = Core.twoNumbers(m, mS[j], D.spreads);
      else score[j] = S.edited ? -Core.run(S.pos, D.sources[j].u[T - 1], T).score : loss(T, S.target, j);
      if (performance.now() - last > 14) { bar.value = done / lib.length; status.textContent = `Compared with ${done + 1} of ${lib.length} stored arrays`; await pause(); if (!live()) return; last = performance.now(); }
    }
    order = lib.slice().sort((a, b) => score[a] - score[b]).slice(0, 3);
  }
  const ms = performance.now() - started, stored = !S.edited && k === 'best'; bar.value = 1; if (!live()) return;
  if (keep < 0) S.found = []; const next = [];
  for (const [r, j] of order.entries()) {
    const f = { j, m: mS[j], value: score[j], rank: r }; next.push(f); if (keep < 0) { S.found = next.slice(); cards(); redraw(); await wait(240); if (!live()) return; }
    const s = await sim(S.pos, D.sources[j].u[T - 1], T, live); if (!s) return; f.score = s.score; f.loss = S.edited ? null : 1 - s.score / D.targets[S.target].r[T - 1]; if (keep < 0) { cards(); await wait(200); if (!live()) return; }
  }
  const top = Math.max(...next.map(f => f.score)); next.forEach(f => { f.best = f.score === top; }); const old = keep >= 0 && S.found[keep] ? S.found[keep].j : -1; S.found = next; bar.hidden = true;
  status.textContent = k === 'fixed' ? 'The same three for every target. Pick one.' : `${stored ? 'Ranked by the stored values of the paper' : `${lib.length} arrays compared in ${ms.toFixed(0)} ms`}. Pick one.`;
  if (keep >= 0) { const at = next.findIndex(f => f.j === old); if (at >= 0) { S.sel = at; dynamics(); } else choose(0, true); } cards(); title(); redraw();
}
function cards() {
  $('cards').innerHTML = [0, 1, 2].map(k => { const f = S.found[k]; if (!f) return `<div class="hole">${k + 1}</div>`; const s = D.sources[f.j], v = S.method === 'fixed' ? `number ${k + 1} of the list` : S.method === 'best' ? '' : `${METHODS[S.method][2]} = ${f.value.toFixed(/GW/.test(S.method) ? 4 : 2)}`;
    return `<button type="button" class="card" data-k="${k}" aria-pressed="${S.sel === k}"><canvas id="mini${k}"></canvas><div><b>${k + 1}. ${nice(s.f)}</b><span>${s.p.length} atoms</span></div><div><span>${v}</span><span class="${f.best ? 'best' : ''}">${f.score == null ? 'scoring…' : f.loss == null ? `score ${f.score.toFixed(3)}` : `loss ${pct(Math.max(0, f.loss))}`}${f.best ? (S.edited ? ', highest' : ', lowest') : ''}</span></div></button>`; }).join('');
}
$('cards').onclick = e => { const b = e.target.closest('.card'); if (b) choose(+b.dataset.k); };
function choose(k, quick) {
  S.sel = k; S.pair = null; cards(); title(); driveButtons(); $('ot').hidden = false; solveOT(!quick); dynamics(); panels();
  if (quick || calm) { S.sep = 1; return redraw(); } const from = S.sep = 0, t0 = performance.now(), id = S.otJob; (function up(t) { if (id !== S.otJob) { S.sep = Math.max(S.sep, S.sel >= 0 ? 1 : 0); return; } const x = Math.min(1, Math.max(0, (t - t0) / 700)); S.sep = 1 - Math.pow(1 - x, 3); redraw(); if (x < 1) requestAnimationFrame(up); })(t0);
}

// ---------------------------------------------------------------- transport, solved and shown live
async function solveOT(animate) {
  const id = ++S.otJob, live = () => id === S.otJob, f = S.found[S.sel], a = S.m, b = f.m, lens = S.lens = ['GW', 'FGW', 'W1'].includes(S.method) ? S.method : 'D0', t0 = performance.now(); if (animate) S.pair = null;
  const other = lens !== S.method, view3 = { a: S.pos, b: D.sources[f.j].p, from: S.frame ? S.lay : null }, set = r => { S.ot = r; const l = r.placed || Core.lay(view3.a, view3.b, { T: r.plan, from: view3.from }); S.lay = l.t; S.src = l.points; S.upright = l.upright; };
  $('othead').textContent = { D0: 'Optimal transport of local environments', GW: 'Gromov–Wasserstein transport', FGW: 'Fused Gromov–Wasserstein transport', W1: 'Optimal transport of degrees' }[lens];
  $('otnote').textContent = (other ? 'The chosen rule makes no transport plan, so D₀ is shown for comparison. ' : '') + { D0: 'Each entry is the cost of turning the surroundings of one atom into those of another, under the best of 120 matchings. The plan moves all mass at the least total cost.', GW: 'The cost of a pair depends on the plan itself: it is the mismatch of all couplings, given where the other atoms go. The solver starts again and again and keeps the best plan.', FGW: 'The cost of a pair is half the cost between the two surroundings, as in D₀, and half the mismatch of all couplings, as in GW. The solver starts from the plan of D₀ and from random plans, and keeps the best.', W1: 'The cost is the difference of two degrees. In one dimension the best plan matches the atoms in sorted order.' }[lens];
  if (lens === 'GW' || lens === 'FGW') {
    const fused = lens === 'FGW', M = fused ? Core.atomCosts(a, b) : null;
    const starts = Core.gwStarts(a, b, Core.d0Detail(a, b).plan, animate ? (fused ? 60 : 200) : 12, Math.random); let best = null;
    for (const [k, T] of starts.entries()) { const r = Core.gwFrom(a.K, b.K, T, M, fused ? .5 : 1); if (!best || r.value < best.value - 1e-9) { best = r; set(r); S.shown = r.plan; matrices(); redraw(); }
      if (animate && k % 4 === 3) { $('otstep').textContent = `start ${k + 1} of ${starts.length}: best ${lens} = ${best.value.toFixed(5)}`; await pause(); if (!live()) return; } }
    $('otstep').textContent = `${lens} = ${best.value.toFixed(5)}, best of ${starts.length} starts`; return;
  }
  const r = lens === 'W1' ? Core.w1(a, b, view3) : Core.d0Detail(a, b, view3), ms = performance.now() - t0; set(r);
  const done = () => { S.shown = r.plan; $('otstep').textContent = `${METHODS[lens][2]} = ${r.value.toFixed(4)}, solved exactly in ${ms.toFixed(1)} ms with ${r.steps.length} steps`; if (!S.pair) { let top = [0, 0], c = -1; if (lens === 'D0') r.plan.forEach((row, i) => row.forEach((x, j) => { if (x > 1e-9 && x * 10 - r.cost[i][j] * .001 > c) { c = x * 10 - r.cost[i][j] * .001; top = [i, j]; } })); local(top, false); } else local(S.pair); matrices(); redraw(); };
  if (!animate || calm) return done();
  const P = a.K.map(() => new Float64Array(b.n)); S.shown = P; local(null); matrices(); await wait(700); if (!live()) return; let moved = 0, value = 0;
  for (const [k, step] of r.steps.entries()) { for (const [i, j, x] of step) { P[i][j] += x; moved += x; value += x * r.cost[i][j]; } $('otstep').textContent = `step ${k + 1} of ${r.steps.length}: ${(100 * Math.min(1, moved)).toFixed(0)}% of the mass moved`; matrices(); redraw(); await wait(Math.min(110, 2400 / r.steps.length)); if (!live()) return; }
  done();
}
$('replay').onclick = () => { if (S.sel >= 0) solveOT(true); };
const cell = (v, x, key, text, extra = '') => `<i ${extra} style="background:color-mix(in srgb,var(--${key}) ${Math.round(100 * Math.min(1, x))}%,var(--tint));${x > .55 ? 'color:var(--on)' : ''}">${text}</i>`;
function table(id, rows, cols, f, rk = 'r', ck = 'c') { const e = $(id); e.style.gridTemplateColumns = `repeat(${cols + 1},auto)`; let h = '<i></i>'; for (let j = 0; j < cols; j++) h += `<i class="h ${ck}">${j + 1}</i>`; for (let i = 0; i < rows; i++) { h += `<i class="h ${rk}">${i + 1}</i>`; for (let j = 0; j < cols; j++) h += f(i, j); } e.innerHTML = h; }
function linkNote() {
  const e = $('linknote'), r = S.ot; if (!r || S.sel < 0) { e.textContent = ''; return; }
  const like = { D0: 'the surroundings match as well as possible', GW: 'the couplings of all pairs match as well as the solver could find', FGW: 'surroundings and couplings together match as well as the solver could find', W1: 'the degrees match as well as possible' }[S.lens], n = S.m.n; let i = S.pair ? S.pair[0] : 0; const to = [...r.plan[i]].map((f, j) => [f, j]).filter(x => x[0] > 1e-9).sort((a, b) => b[0] - a[0]);
  e.innerHTML = `<b>Orange lines: who is matched with whom.</b> Each line joins a target atom (green) to a stored atom (blue), chosen so that, over all atoms, ${like}. They are the transport plan, not forces between atoms. Every target atom has the same weight, 100% / ${n} = ${(100 / n).toFixed(1)}%, and may split it over several stored atoms; thicker lines carry more. Here target atom ${i + 1} sends ${to.map(([f, j]) => `${(100 * f).toFixed(1)}% to stored atom ${j + 1}`).join(', ').replace(/, ([^,]*)$/, ' and $1')}. The stored array is turned, mirrored and shifted to make as many links stand upright as the search can find, which changes no distance${/GW/.test(S.lens) ? '' : '; of several equally good plans, the straightest one found is shown'}. Upright here (within 1 µm): ${(100 * S.upright).toFixed(0)}% of the mass. Point at an atom to see its shares.`;
}
function matrices() {
  linkNote();
  const r = S.ot, n = S.m.n, m = S.found[S.sel].m.n, top = Math.max(...r.cost.map(x => Math.max(...x)), 1e-9), full = 1 / Math.max(n, m), on = (i, j) => `data-i="${i}" data-j="${j}"${S.pair && S.pair[0] === i && S.pair[1] === j ? ' class="on"' : ''}`;
  table('cost', n, m, (i, j) => cell(0, .5 * r.cost[i][j] / top, 'soft', r.cost[i][j].toFixed(2), on(i, j))); table('plan', n, m, (i, j) => { const f = S.shown[i][j]; return cell(0, f < 1e-9 ? 0 : .15 + .85 * f / full, 'ot', f < 1e-9 ? '' : (100 * f).toFixed(1), on(i, j)); });
}
for (const id of ['cost', 'plan']) $(id).onclick = e => { const c = e.target.closest('[data-i]'); if (c) choosePair(+c.dataset.i, +c.dataset.j); };
function choosePair(i, j) { if (!S.ot || S.sel < 0) return; if (i == null) S.pair = null; else { S.pair = [i, j]; S.focus = null; focusNote(); } matrices(); local(S.pair); redraw(); }
function local(p, mark = true) {
  const e = $('local'); if (!p) { e.innerHTML = '<p class="note">Click an atom, a link, or a matrix entry to see the two local structures that are matched.</p>'; return; }
  const [i, j] = p, r = S.ot, b = S.found[S.sel].m; if (mark) S.pair = p;
  if (S.lens !== 'D0') { e.innerHTML = `<p>Target atom ${i + 1} has degree ${S.m.degree[i].toFixed(2)}, stored atom ${j + 1} has degree ${b.degree[j].toFixed(2)}.</p><p class="note">${S.lens === 'W1' ? 'This method sees nothing else of the surroundings.' : S.lens === 'FGW' ? 'FGW pays the cost between these surroundings and, on top, the mismatch of the couplings to all other atoms.' : 'GW compares each atom through its couplings to all others, so it has no local block to show.'} Choose D₀ to see matched environments.</p>`; return; }
  const q = r.pair[i][j], K = (m, at, k, l) => m.K[at[k]][at[l]], A = [...Array(6).keys()], heads = (at, c) => at.map(x => `<i class="h ${c}">${x + 1}</i>`).join('');
  const block = (m, at, key, c) => `<div class="mat" style="grid-template-columns:repeat(7,auto)"><i></i>${heads(at, c)}${A.map(k => `<i class="h ${c}">${at[k] + 1}</i>` + A.map(l => { const v = K(m, at, k, l); return cell(0, .85 * v, key, v < .05 ? '' : v > .995 ? '1' : v.toFixed(2).slice(1)); }).join('')).join('')}</div>`;
  const w = (k, l) => Math.max(K(S.m, q.a, 0, k), K(S.m, q.a, 0, l), K(b, q.b, 0, k), K(b, q.b, 0, l)); let sum = 0;
  const diff = `<div class="mat" style="grid-template-columns:repeat(7,auto)"><i></i>${A.map(k => `<i class="h">${k + 1}</i>`).join('')}${A.map(k => `<i class="h">${k + 1}</i>` + A.map(l => { if (l <= k) return '<i></i>'; const v = w(k, l) * Math.abs(K(S.m, q.a, k, l) - K(b, q.b, k, l)); sum += v; return cell(0, .1 + .9 * v, 'ot', v < .005 ? '0' : v.toFixed(2).replace(/^0/, '')); }).join('')).join('')}</div>`;
  e.innerHTML = `<p>Target atom ${i + 1} and stored atom ${j + 1}, each with its five nearest atoms. Entries are couplings <i>K</i>; the order of the stored atoms is the best matching.</p><div class="trio"><div>Target${block(S.m, q.a, 'tgt', 'r')}</div><div>Stored${block(b, q.b, 'src', 'c')}</div><div>Weighted difference${diff}</div></div><p class="num">The differences add up to the cost <i>c</i> = ${sum.toFixed(3)}. ${r.plan[i][j] > 1e-9 ? `The plan moves ${(100 * r.plan[i][j]).toFixed(1)}% of the mass here.` : 'The plan does not use this pair.'}</p>`;
}

// ---------------------------------------------------------------- pulse, Hamiltonian
let showDrive; function driveButtons() { showDrive = seg('drive', [['own', 'Its own optimal pulse'], ...(S.sel >= 0 ? [['found', `Pulse of stored array ${S.sel + 1}`]] : [])], () => S.drive, k => { S.drive = k; now(); redraw(); }); }
function now() {
  const T = S.turns, u = pulse(), t = S.t, sim = S.drive === 'found' ? S.viaSel : S.own, om = Core.omega(u, t), de = Core.delta(u, t), ref = D.targets[S.target].r[T - 1];
  $('hnow').textContent = `Now, at t = ${(t * T / 2).toFixed(2)} µs:`; $('hom').textContent = `Ω/2π = ${om.toFixed(2)} MHz`; $('hde').textContent = `Δ/2π = ${minus(de.toFixed(2))} MHz`;
  $('hsign').textContent = de > .005 ? 'Now positive: excitation is favored.' : de < -.005 ? 'Now negative: the ground state is favored.' : 'Now about zero: neither state is favored.';
  let v = 0; for (let i = 0; i < S.m.n; i++) for (let j = i + 1; j < S.m.n; j++) if (S.m.K[i][j] > v) v = S.m.K[i][j]; $('hv').textContent = `strongest V/2π = ${mhz(v / (1 - v))} MHz`;
  $('now').textContent = sim ? `Final score ${sim.score.toFixed(4)}${S.edited ? ' (no reference for an array you changed)' : `, loss ${pct(Math.max(0, 1 - sim.score / ref))}`}. Blockade radius now ${om < .02 ? 'undefined, the drive is off' : `${(UM * Math.pow(om, -1 / 6)).toFixed(1)} µm`}.` : 'Simulating the dynamics…'; pulsePlot(); focusNote();
}
function pulsePlot() {
  const e = $('pulse'), w = e.clientWidth || 500, x0 = 46, x1 = w - 12, T = S.turns, X = t => x0 + t * (x1 - x0), own = D.targets[S.target].u[T - 1], other = S.sel >= 0 ? D.sources[S.found[S.sel].j].u[T - 1] : null; let h = '';
  const panel = (y0, y1, lo, hi, f, ticks, name) => { const Y = v => y1 + (v - lo) / (hi - lo) * (y0 - y1), path = u => Array.from({ length: 61 }, (_, k) => `${k ? 'L' : 'M'}${X(k / 60).toFixed(1)} ${Y(f(u, k / 60)).toFixed(1)}`).join('');
    ticks.forEach(v => { h += `<line x1="${x0}" x2="${x1}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text class="q" x="${x0 - 7}" y="${Y(v) + 5}" text-anchor="end">${minus(String(v))}</text>`; }); h += `<text x="${x0}" y="${y0 - 7}">${name}</text>`;
    if (other) h += `<path d="${path(other)}" fill="none" stroke="var(--src)" stroke-width="2.2" stroke-dasharray="6 4"/>`; h += `<path d="${path(own)}" fill="none" stroke="var(--tgt)" stroke-width="2.4"/><circle cx="${X(S.t)}" cy="${Y(f(pulse(), S.t))}" r="5" fill="${S.drive === 'found' ? 'var(--src)' : 'var(--tgt)'}"/>`; };
  panel(20, 82, 0, 1, Core.omega, [0, 1], 'Rabi frequency Ω/2π (MHz)'); panel(118, 196, -4, 4, Core.delta, [-4, 0, 4], 'Detuning Δ/2π (MHz)');
  const runs = [[S.viaSel, 'src'], [S.own, 'tgt']].filter(r => r[0]), all = runs.flatMap(r => r[0].scores), top = Math.max(.5, ...all), low = Math.min(0, ...all), Y = v => 296 - (v - low) / (top - low) * 62;
  h += `<text x="${x0}" y="227">Score if the pulse stopped here</text><line x1="${x0}" x2="${x1}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--rule)"/><text class="q" x="${x0 - 7}" y="${Y(0) + 5}" text-anchor="end">0</text><line x1="${x0}" x2="${x1}" y1="${Y(.5)}" y2="${Y(.5)}" stroke="var(--rule)"/><text class="q" x="${x0 - 7}" y="${Y(.5) + 5}" text-anchor="end">0.5</text>`;
  for (const [r, key] of runs) { const own = key === 'tgt'; h += `<path d="${r.scores.map((v, k) => `${k ? 'L' : 'M'}${X(k / r.steps).toFixed(1)} ${Y(v).toFixed(1)}`).join('')}" fill="none" stroke="var(--${key})" stroke-width="2.3"${own ? '' : ' stroke-dasharray="6 4"'}/><circle cx="${X(1)}" cy="${Y(r.score)}" r="6" fill="var(--bg)" stroke="var(--${key})" stroke-width="2.5"/>`; }
  h += `<text class="q" x="${x1}" y="227" text-anchor="end">only the end counts</text>`;
  for (let k = 0; k <= T; k++) h += `<text class="q" x="${X(k / T)}" y="318" text-anchor="${k === T ? 'end' : 'middle'}">${k / 2}${k === T ? ' µs' : ''}</text>`;
  h += `<line x1="${X(S.t)}" x2="${X(S.t)}" y1="20" y2="300" stroke="var(--ink)"/>`; const lx = x1; h += `<text x="${lx}" y="111" text-anchor="end"><tspan fill="var(--tgt)">solid: own</tspan>${other ? '<tspan fill="var(--src)" dx="10">dashed: stored</tspan>' : ''}</text>`; e.innerHTML = h;
}
function ham() {
  const m = S.m, n = m.n, V = S.hkind === 'V'; table('ham', n, n, (i, j) => { if (i === j) return cell(0, 0, 'soft', V ? '' : '1'); const k = m.K[i][j]; return cell(0, .9 * k, 'tgt', V ? (Core.V(m.R[i][j]) < .05 ? '·' : mhz(Core.V(m.R[i][j]))) : k < .05 ? '·' : k.toFixed(2).slice(1), `data-i="${i}" data-j="${j}"`); }, 'r', 'r');
  $('hnote').textContent = `Row i, column j: ${V ? 'Interaction V/2π in MHz' : 'Bounded coupling K = V/(1+V)'} between target atoms. A dot is less than 0.05. With ${n} atoms, each in the ground or the Rydberg state, H acts on 2^${n} = ${(2 ** n).toLocaleString('en')} states.`;
}
$('ham').onpointerover = e => { const c = e.target.closest('[data-i]'); if (!c) return; const i = +c.dataset.i, j = +c.dataset.j; S.hover = i === j ? null : { kind: 'edge', key: 'tgt', i: Math.min(i, j), j: Math.max(i, j), m: S.m }; redraw(); }; $('ham').onpointerleave = () => { S.hover = null; redraw(); };
function panels() { now(); ham(); redraw(); }
$('t').oninput = e => { S.t = e.target.value / 1000; now(); redraw(); };
let playing = 0; $('play').onclick = () => { if (playing) { playing = 0; $('play').textContent = 'Play'; return; } const id = playing = Math.random(), from = S.t > .99 ? 0 : S.t, t0 = performance.now(); $('play').textContent = 'Pause';
  requestAnimationFrame(function go(t) { if (playing !== id) return; S.t = Math.min(1, from + Math.max(0, t - t0) / 5000); $('t').value = 1000 * S.t; now(); redraw(); if (S.t < 1) requestAnimationFrame(go); else { playing = 0; $('play').textContent = 'Play'; } }); };

// ---------------------------------------------------------------- controls
const fams = {}; D.targets.forEach((t, i) => { ((fams[t.c] ??= {})[t.f] ??= []).push(i); });
$('family').innerHTML = `<option value="">Any family</option>` + Object.entries(fams).map(([c, f]) => `<optgroup label="${c[0].toUpperCase() + c.slice(1)}">${Object.entries(f).map(([k, v]) => `<option value="${k}">${nice(k)} (${v.length})</option>`).join('')}</optgroup>`).join('');
const draw1 = () => { const f = $('family').value, pool = D.targets.map((_, i) => i).filter(i => (!f || D.targets[i].f === f) && i !== S.target); setTarget(pool[Math.floor(Math.random() * pool.length)]); };
$('random').onclick = draw1; $('family').onchange = draw1; $('solve').onclick = () => search();
$('method').innerHTML = Object.entries(METHODS).map(([k, v]) => `<option value="${k}">${v[0]}</option>`).join(''); const about = () => { $('about').textContent = METHODS[S.method][1]; $('ranknote').textContent = (S.method === 'best' ? 'Ranked by the loss itself, which a real user would not know in advance.' : S.method === 'fixed' ? 'The order of the list is the same for every target.' : 'Ranked by distance, which needs only positions.') + ' The loss is found by running each stored pulse on the target: lower is better.'; };
$('method').onchange = e => { S.method = e.target.value; about(); search(); }; about();
seg('turns', PI.map((p, i) => [i + 1, `${p} <small>(${(i + 1) / 2} µs)</small>`]), () => S.turns, k => { S.turns = +k; const again = S.found.length; if (again) search(); dynamics(); panels(); });
seg('blockade', [['off', 'Off'], ['max', 'At Ω max'], ['now', 'At this moment']], () => S.blockade, k => { const first = S.blockade === 'off'; S.blockade = k; if (k === 'off') S.focus = null; else if (first) S.focus = busiest(); focusNote(); redraw(); });
seg('edges', [['near', 'Within Rb'], ['all', 'All pairs']], () => S.edges, k => { S.edges = k; redraw(); });
seg('edit', [['off', 'Fixed'], ['on', 'Drag to move']], () => S.edit, k => { S.edit = k; view.classList.toggle('move', k === 'on'); });
seg('hkind', [['V', 'V in MHz'], ['K', 'Bounded K']], () => S.hkind, k => { S.hkind = k; ham(); });

// ---------------------------------------------------------------- the sections below
$('methods').innerHTML = Object.entries(METHODS).map(([, v]) => `<div><dt>${v[0]}</dt><dd>${v[1]}</dd></div>`).join('');
const effort = [['Three nearest (ours)', 'D0, best of 3'], ['Generic pulse', 'generic pulse'], ['From a random pulse', 'random pulse']], runsOf = (d, s) => +F.effort.find(r => r.duration === d && r.start === s).evaluations, most = Math.max(...F.effort.map(r => +r.evaluations));
$('effort').innerHTML = NAMES.map((d, i) => `<p style="margin:12px 0 2px">Ω<sub>max</sub>T = ${PI[i]}</p>` + effort.map(([n, s], k) => `<div class="row${k ? '' : ' d'}"><span>${n}</span><span><em style="width:${78 * runsOf(d, s) / most}%"></em>${runsOf(d, s).toFixed(1)}</span></div>`).join('')).join('');
const R = { k: '3', s: 'test' }; function bars() {
  const rows = F.main.filter(r => r.set === R.s && r['pulses tried'] === R.k), v = r => +r['mean loss (%)'], top = Math.max(...F.main.filter(r => r['pulses tried'] === R.k).map(v));
  $('bars').innerHTML = NAMES.map((d, i) => `<div><h3>Ω<sub>max</sub>T = ${PI[i]}</h3>${rows.filter(r => r.duration === d).map(r => `<div class="row${/D_0/.test(r.method) ? ' d' : ''}"><span>${/D_0/.test(r.method) ? '<i>D</i><sub>0</sub> (ours)' : r.method.replace('W_1', 'W₁')}</span><span><em style="width:${74 * v(r) / top}%"></em>${v(r).toFixed(1)}%</span></div>`).join('')}</div>`).join('');
  const d = F.diffs.filter(r => r.set === R.s && r['pulses tried'] === R.k), num = x => minus((+x).toFixed(1).replace(/^-0\.0$/, '0.0'));
  $('diffs').innerHTML = `<thead><tr><th>${R.k === '1' ? 'One pulse' : 'Best of three'}, loss minus loss of <i>D</i><sub>0</sub></th>${PI.map(p => `<th>${p}</th>`).join('')}</tr></thead><tbody>${[...new Set(d.map(r => r.method))].map(m => `<tr><td>${m.replace('W_1', 'W₁')}</td>${NAMES.map(t => { const r = d.find(r => r.method === m && r.duration === t); return `<td>${num(r['difference to D0 (points)'])} <span>[${num(r['95% low'])}, ${num(r['95% high'])}]</span></td>`; }).join('')}</tr>`).join('')}</tbody>`; }
seg('rk', [['1', 'One pulse'], ['3', 'Best of three']], () => R.k, k => { R.k = k; bars(); }); seg('rs', [['test', '100 test targets'], ['further', '200 further targets']], () => R.s, k => { R.s = k; bars(); }); bars();
function reach() {
  const e = $('reach'), w = e.clientWidth || 500, a = Object.keys(F.limits[0]), rows = F.limits.filter(r => r.panel === 'b').map(r => [r[a[1]], +r[a[2]], +r[a[3]], +r[a[4]], +r[a[5]]]), X = t => 50 + t / 5.2 * (w - 64), Y = v => 250 - (v - 3) / 3 * 225; let h = '';
  [3, 4, 5, 6].forEach(v => { h += `<line x1="50" x2="${w - 10}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text class="q" x="42" y="${Y(v) + 5}" text-anchor="end">${v}</text>`; }); [0, 1, 2, 3, 4, 5].forEach(t => { h += `<text class="q" x="${X(t)}" y="270" text-anchor="middle">${t}</text>`; }); h += `<text x="${X(2.6)}" y="292" text-anchor="middle">Sweep time (µs)</text><text x="50" y="14">Atoms needed</text>`;
  const m = rows.filter(r => r[0] === 'measured'); h += `<path d="${m.map((r, k) => `${k ? 'L' : 'M'}${X(r[1])} ${Y(r[2])}`).join('')}" fill="none" stroke="var(--ink)" stroke-width="2"/>`;
  m.forEach(r => { h += `<line x1="${X(r[1])}" x2="${X(r[1])}" y1="${Y(r[3])}" y2="${Y(r[4])}" stroke="var(--ink)" stroke-width="2"/><circle cx="${X(r[1])}" cy="${Y(r[2])}" r="5" fill="var(--ink)"><title>${r[1]} µs: ${r[2].toFixed(1)} atoms (${r[3].toFixed(1)} to ${r[4].toFixed(1)})</title></circle>`; }); rows.filter(r => r[0] === 'weakened').forEach(r => { h += `<rect x="-5" y="-5" width="10" height="10" transform="translate(${X(r[1])} ${Y(r[2])}) rotate(45)" fill="var(--tint)" stroke="var(--ot)" stroke-width="2"/>`; });
  h += `<text x="${X(4.2)}" y="${Y(4.45)}">measured</text><text x="${X(.35)}" y="${Y(4.72)}" style="fill:var(--ot)">weakened fast sweeps</text>`; e.innerHTML = h;
}

const onSize = new ResizeObserver(() => { redraw(); pulsePlot(); reach(); });
colours(); const start = Math.max(0, D.targets.findIndex(t => t.id === 'kagome-083')); setTarget(start); onSize.observe(view); onSize.observe($('reach'));
const theme = () => { colours(); redraw(); }; matchMedia('(prefers-color-scheme: dark)').addEventListener('change', theme); const onTheme = new MutationObserver(theme); onTheme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
search().then(() => { if (S.found.length) choose(0); });
window.demo = { pick: i => picks.find(p => p.kind === 'atom' && p.key === 'tgt' && p.i === i).at, S, D, search, choose, choosePair, setTarget, moveAtom, settle };      // for the tests of the page
}
