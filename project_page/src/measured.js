// The measured shots of Kim et al. and what the surroundings of an atom predict about it.
{
const $ = id => document.getElementById(id), M = JSON.parse($('shots').textContent), SIZES = [1, 2, 3, 4, 6, 9, 13], W = M.cols, H = M.rows, C = 40;
const S = { run: 1, shot: 0, m: 6, view: 'near', atom: -1 };
const xy = s => [s % W, Math.floor(s / W)], dist = (a, b) => { const [x, y] = xy(a), [u, v] = xy(b); return (x - u) ** 2 + (y - v) ** 2; };
const run = () => M.runs[S.run], shot = () => run().shots[S.shot], pc = x => `${x}%`;
function seg(id, items, key) {
  const e = $(id); e.innerHTML = items.map(([k, l]) => `<button type="button" data-k="${k}">${l}</button>`).join('');
  const show = () => e.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(String(S[key]) === b.dataset.k)));
  e.onclick = ev => { const b = ev.target.closest('button'); if (b) { S[key] = key === 'view' ? b.dataset.k : +b.dataset.k; if (key === 'run') { S.shot = 0; S.atom = -1; } show(); draw(); } }; show();
}
function central() { const f = shot().filled; return f.reduce((best, s, i) => dist(s, 5 * W + 8) < dist(f[best], 5 * W + 8) ? i : best, 0); }

/* The m - 1 nearest filled sites; atoms tied for the last place are listed apart, each counts equally often. */
function surroundings(i) {
  const f = shot().filled, others = f.map((s, j) => [dist(s, f[i]), j]).filter(x => x[1] !== i).sort((a, b) => a[0] - b[0]);
  if (S.m === 1) return { sure: [], tied: [] };
  const last = others[Math.min(S.m - 2, others.length - 1)][0], sure = others.filter(x => x[0] < last).map(x => x[1]), tied = others.filter(x => x[0] === last).map(x => x[1]);
  return sure.length + tied.length <= S.m - 1 ? { sure: [...sure, ...tied], tied: [] } : { sure, tied };
}

function draw() {
  const x = shot(), f = x.filled; if (S.atom < 0 || S.atom >= f.length) S.atom = central();
  const near = surroundings(S.atom), at = s => xy(s).map(v => C / 2 + v * C);
  let h = '';
  for (let s = 0; s < W * H; s++) { const [a, b] = at(s); h += `<circle cx="${a}" cy="${b}" r="2" fill="var(--rule)"/>`; }
  const [cx, cy] = at(f[S.atom]);
  for (const [list, dash] of [[near.sure, ''], [near.tied, '4 3']]) for (const j of list) { const [a, b] = at(f[j]); h += `<path d="M${cx} ${cy}L${a} ${b}" stroke="var(--ot)" stroke-width="3" stroke-dasharray="${dash}" opacity=".8"/>`; }
  f.forEach((s, i) => {
    const [a, b] = at(s), real = x.excited[i] === '1', p = S.view === 'real' ? (real ? 100 : 0) : x[S.view === 'degree' ? 'degree' : S.m][i];
    const ringed = i === S.atom || near.sure.includes(i) || near.tied.includes(i), name = `Atom in row ${xy(s)[1] + 1}, column ${xy(s)[0] + 1}: ${S.view === 'real' ? (real ? 'read as excited' : 'read as not excited') : `predicted ${p}% excited`}`;
    h += `<g data-i="${i}" tabindex="0" role="button" aria-label="${name}" style="cursor:pointer"><circle cx="${a}" cy="${b}" r="14" fill="color-mix(in srgb,var(--src) ${p}%,var(--bg))" stroke="${ringed ? 'var(--ot)' : 'var(--src)'}" stroke-width="${i === S.atom ? 5 : ringed ? 3 : 1.5}"/>`
      + (S.view === 'real' ? '' : `<text x="${a}" y="${b + 4}" text-anchor="middle" style="font-size:12px" fill="${p > 55 ? 'var(--on)' : 'var(--ink)'}">${p}</text>`) + '</g>';
  });
  $('lattice').innerHTML = h;
  const [col, row] = xy(f[S.atom]), where = S.m === 1 ? 'its site alone' : `it and its ${S.m - 1} nearest atom${S.m > 2 ? 's' : ''}`;
  $('atomnote').innerHTML = `<b>Ringed atom</b> (row ${row + 1}, column ${col + 1}). From ${where}: <b>${pc(x[S.m][S.atom])}</b> chance of being excited. From its degree alone: ${pc(x.degree[S.atom])}. In this shot it was read as <b>${x.excited[S.atom] === '1' ? 'excited' : 'not excited'}</b>.`;
  const bits = list => list.reduce((a, p, i) => a - Math.log2(x.excited[i] === '1' ? Math.max(p, 1) / 100 : Math.max(100 - p, 1) / 100), 0) / list.length;
  $('shotnote').textContent = `Shot ${S.shot + 1} of the ${run().shots.length} shown: ${f.length} atoms, ${[...x.excited].filter(c => c === '1').length} read as excited. Error of this shot in bits per atom, lower is better: ${bits(x[S.m]).toFixed(3)} from surroundings, ${bits(x.degree).toFixed(3)} from degree.`;
  gain();
}

/* gain over knowing the site alone, over all locked shots of this sweep time */
function gain() {
  const b = run().bits, val = k => 1000 * (b['1'] - b[k]), top = 56, X = i => 46 + i * 62, Y = v => 230 - v / top * 200; let h = '';
  for (const v of [0, 20, 40]) h += `<path d="M40 ${Y(v)}H430" stroke="var(--rule)"/><text x="34" y="${Y(v) + 5}" text-anchor="end">${v}</text>`;
  h += `<path d="M40 ${Y(val('degree'))}H430" stroke="var(--soft)" stroke-width="2" stroke-dasharray="6 4"/><text x="430" y="${Y(val('degree')) - 6}" text-anchor="end">degree only</text>`;
  h += `<polyline fill="none" stroke="var(--ot)" stroke-width="2.5" points="${SIZES.map((m, i) => `${X(i)},${Y(val(m))}`)}"/>`;
  SIZES.forEach((m, i) => { h += `<circle cx="${X(i)}" cy="${Y(val(m))}" r="${m === S.m ? 7 : 4}" fill="var(--ot)"/><text x="${X(i)}" y="252" text-anchor="middle" ${m === S.m ? 'font-weight="600"' : ''}>${m}</text>`; });
  $('gain').innerHTML = h + `<text x="235" y="274" text-anchor="middle">atoms in the surroundings, m</text>`;
  $('gainnote').textContent = `Millibits per atom gained over knowing only the site, on all ${run().judged.toLocaleString('en')} locked shots at ${run().sweep} µs. At m = ${S.m}: ${val(S.m).toFixed(1)}; degree only: ${val('degree').toFixed(1)}.`;
}

const pick = e => { const g = e.target.closest('g[data-i]'); if (g) { S.atom = +g.dataset.i; draw(); return true; } };
$('lattice').onclick = pick;
$('lattice').onkeydown = e => { if ((e.key === 'Enter' || e.key === ' ') && pick(e)) { e.preventDefault(); $('lattice').querySelector(`g[data-i="${S.atom}"]`).focus(); } };
$('nextshot').onclick = () => { const n = run().shots.length; S.shot = (S.shot + 1 + Math.floor(Math.random() * (n - 1))) % n; S.atom = -1; draw(); };
seg('sweep', M.runs.map((r, i) => [String(i), `${r.sweep} µs`]), 'run');
seg('msize', SIZES.map(m => [String(m), String(m)]), 'm');
seg('lview', [['near', 'Predicted from surroundings'], ['degree', 'Predicted from degree'], ['real', 'Measured']], 'view');
draw();
}
