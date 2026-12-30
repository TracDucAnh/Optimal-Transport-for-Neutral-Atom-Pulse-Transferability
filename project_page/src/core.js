/* The methods of the paper, computed in the browser. Lengths in blockade radii, Omega_max = 1, unless a name ends in _um.
 * No dependency on the page: also loaded by project_page/src/test_core.js. */
const Core = (() => {
  const RB_UM = 7.2, M = 6, G0 = 0.83, G1 = 1.2;

  // ---------------------------------------------------------------- interactions
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const V = r => Math.pow(r, -6);
  function matrices(pos) {
    const n = pos.length, R = [], K = [];
    for (let i = 0; i < n; i++) {
      R.push(new Float64Array(n)); K.push(new Float64Array(n));
      for (let j = 0; j < n; j++) { R[i][j] = dist(pos[i], pos[j]); K[i][j] = i === j ? 1 : 1 / (1 + Math.pow(R[i][j], 6)); }
    }
    const degree = K.map(row => row.reduce((a, b) => a + b, 0) - 1);
    const nn = R.map((row, i) => Math.min(...Array.from(row).filter((_, j) => j !== i)));
    return { n, R, K, degree, meanDegree: mean(degree), meanNN: mean(nn) };
  }
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

  // ---------------------------------------------------------------- environments and their cost (equation 4)
  const PAIRS = []; for (let k = 0; k < M; k++) for (let l = k + 1; l < M; l++) PAIRS.push([k, l]);
  const PERMS = [];
  (function go(head, rest) { if (!rest.length) PERMS.push([0, ...head]); rest.forEach((x, i) => go([...head, x], rest.filter((_, j) => j !== i))); })([], [1, 2, 3, 4, 5]);
  const at = {}; PAIRS.forEach(([k, l], i) => { at[k * M + l] = at[l * M + k] = i; });
  const MOVE = PERMS.map(s => Uint8Array.from(PAIRS.map(([k, l]) => at[s[k] * M + s[l]])));
  function combos(list, k) {
    if (!k) return [[]]; if (list.length < k) return [];
    return [...combos(list.slice(1), k - 1).map(c => [list[0], ...c]), ...combos(list.slice(1), k)];
  }
  function environment(K, atoms) {
    const k = Float64Array.from(PAIRS.map(([a, b]) => K[atoms[a]][atoms[b]])), c = atoms.map(a => K[atoms[0]][a]);
    return { atoms, k, w: Float64Array.from(PAIRS.map(([a, b]) => Math.max(c[a], c[b]))) };
  }
  /* cost of the best matching of two environments, and that matching: atom k of a goes with atom s[k] of b */
  function envCost(a, b) {
    let best = Infinity, which = 0;
    for (let s = 0; s < 120; s++) {
      const mv = MOVE[s]; let t = 0;
      for (let p = 0; p < 15 && t < best; p++) { const q = mv[p]; t += Math.max(a.w[p], b.w[q]) * Math.abs(a.k[p] - b.k[q]); }
      if (t < best) { best = t; which = s; }
    }
    return { c: best, s: PERMS[which] };
  }
  /* Nodes of the transport problem. If atoms tie for the last place, the mass of the atom is shared over the choices.
   * Equal environments of one atom are merged; with all = true, equal environments of all atoms are (same distance, smaller problem). */
  function environments(m, all) {
    const nodes = [];
    for (let i = 0; i < m.n; i++) {
      const o = [...Array(m.n).keys()].filter(j => j !== i).sort((a, b) => m.R[i][a] - m.R[i][b]);
      const last = m.R[i][o[M - 2]], sure = o.filter(j => m.R[i][j] < last - 1e-6), tied = o.filter(j => Math.abs(m.R[i][j] - last) <= 1e-6);
      const list = combos(tied, M - 1 - sure.length);
      for (const c of list) {
        const e = { ...environment(m.K, [i, ...sure, ...c]), atom: i, mass: 1 / m.n / list.length };
        const same = nodes.find(x => (all || x.atom === i) && envCost(x, e).c < 1e-5);
        if (same) same.mass += e.mass; else nodes.push(e);
      }
    }
    return nodes;
  }

  // ---------------------------------------------------------------- exact optimal transport: successive shortest paths
  /* Returns {plan, value, steps}; steps lists the mass sent along each path, in order, to replay the solution. */
  function emd(p, q, C, record) {
    const n = p.length, m = q.length, N = n + m, left = Float64Array.from(p), need = Float64Array.from(q);
    let low = Infinity; for (const row of C) for (const x of row) if (x < low) low = x;
    const plan = p.map(() => new Float64Array(m)), pot = new Float64Array(N), steps = [];
    const d = new Float64Array(N), from = new Int32Array(N), done = new Uint8Array(N), EPS = 1e-12;
    for (let guard = 0; guard < 20 * N; guard++) {
      d.fill(Infinity); done.fill(0); from.fill(-1);
      let any = false;
      for (let i = 0; i < n; i++) if (left[i] > EPS) { d[i] = 0; any = true; }
      if (!any) break;
      let end = -1;
      for (;;) {
        let u = -1, best = Infinity;
        for (let x = 0; x < N; x++) if (!done[x] && d[x] < best) { best = d[x]; u = x; }
        if (u < 0) break;
        done[u] = 1;
        if (u >= n && need[u - n] > EPS) { end = u; break; }
        if (u < n) for (let j = 0; j < m; j++) {
          const v = n + j; if (done[v]) continue;
          const nd = best + Math.max(0, C[u][j] - low + pot[u] - pot[v]);
          if (nd < d[v] - 1e-15) { d[v] = nd; from[v] = u; }
        } else for (let i = 0; i < n; i++) {
          if (done[i] || plan[i][u - n] <= EPS) continue;
          const nd = best + Math.max(0, -(C[i][u - n] - low) + pot[u] - pot[i]);
          if (nd < d[i] - 1e-15) { d[i] = nd; from[i] = u; }
        }
      }
      if (end < 0) break;
      for (let x = 0; x < N; x++) pot[x] += Math.min(d[x], d[end]);
      let flow = need[end - n], v = end;
      while (from[v] >= 0) { const u = from[v]; if (u >= n) flow = Math.min(flow, plan[v][u - n]); v = u; }
      flow = Math.min(flow, left[v]);
      const step = []; let x = end;
      while (from[x] >= 0) {
        const u = from[x];
        if (u < n) { plan[u][x - n] += flow; if (record) step.push([u, x - n, flow]); }
        else { plan[x][u - n] -= flow; if (record) step.push([x, u - n, -flow]); }
        x = u;
      }
      left[v] -= flow; need[end - n] -= flow; if (record) steps.push(step);
    }
    let value = 0; for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) value += plan[i][j] * C[i][j];
    return { plan, value, steps };
  }

  const costTable = (a, b) => a.map(x => b.map(y => envCost(x, y).c));
  /* D0 between two sets of merged environments: used for ranking. */
  const d0 = (a, b) => emd(a.map(x => x.mass), b.map(x => x.mass), costTable(a, b)).value;

  /* D0 with everything the page shows: plan and cost between atoms, steps, and the matching of each pair. */
  function d0Detail(ma, mb, view) {
    const a = environments(ma), b = environments(mb), match = a.map(x => b.map(y => envCost(x, y)));
    const C = match.map(row => row.map(x => x.c)), p = a.map(x => x.mass), q = b.map(x => x.mass), r = emd(p, q, C, true); let placed = null;
    if (view) { placed = lay(view.a, view.b, { problem: { p, q, C, a: a.map(x => x.atom), b: b.map(x => x.atom) }, from: view.from }); r.plan = placed.nodes; r.steps = placed.steps; }
    const plan = zeros(ma.n, mb.n), cost = zeros(ma.n, mb.n), pair = ma.K.map(() => []);
    a.forEach((x, k) => b.forEach((y, l) => {
      const f = r.plan[k][l], old = pair[x.atom][y.atom];
      plan[x.atom][y.atom] += f; cost[x.atom][y.atom] += f * match[k][l].c;
      if (!old || f > old.f + 1e-12 || (Math.abs(f - old.f) <= 1e-12 && match[k][l].c < old.c)) pair[x.atom][y.atom] = { f, c: match[k][l].c, a: x.atoms, b: match[k][l].s.map(s => y.atoms[s]) };
    }));
    for (let i = 0; i < ma.n; i++) for (let j = 0; j < mb.n; j++) cost[i][j] = plan[i][j] > 1e-12 ? cost[i][j] / plan[i][j] : pair[i][j].c;
    return { value: r.value, placed, plan, cost, pair, steps: r.steps.map(s => s.map(([k, l, f]) => [a[k].atom, b[l].atom, f])), nodes: [a.length, b.length] };
  }
  const zeros = (n, m) => Array.from({ length: n }, () => new Float64Array(m));

  // ---------------------------------------------------------------- the other distances
  function w1(ma, mb, view) {
    const cost = ma.degree.map(x => mb.degree.map(y => Math.abs(x - y)));
    const a = ma.degree.map((x, i) => [x, i]).sort((x, y) => x[0] - y[0]), b = mb.degree.map((x, i) => [x, i]).sort((x, y) => x[0] - y[0]);
    const plan = zeros(ma.n, mb.n), steps = []; let i = 0, j = 0, l = 1 / ma.n, r = 1 / mb.n, value = 0;
    while (i < ma.n && j < mb.n) {                       // in one dimension, matching in sorted order is optimal
      const f = Math.min(l, r), x = a[i][1], y = b[j][1];
      if (f > 1e-12) { plan[x][y] += f; value += f * cost[x][y]; steps.push([[x, y, f]]); }
      l -= f; r -= f;
      if (l <= 1e-12) { i++; l = 1 / ma.n; } if (r <= 1e-12) { j++; r = 1 / mb.n; }
    }
    if (view) { const placed = lay(view.a, view.b, { problem: { p: Array(ma.n).fill(1 / ma.n), q: Array(mb.n).fill(1 / mb.n), C: cost, a: [...ma.K.keys()], b: [...mb.K.keys()] }, from: view.from }); return { value, plan: placed.plan, cost, steps: placed.steps, placed }; }
    return { value, plan, cost, steps };
  }
  const twoNumbers = (ma, mb, s) => Math.abs(ma.meanDegree - mb.meanDegree) / s.mean_degree + Math.abs(ma.meanNN - mb.meanNN) / s.nn_distance;

  /* Cost between atoms: the cost between their environments, transported if an atom has several because of ties. */
  function atomCosts(ma, mb) {
    const group = m => { const out = m.K.map(() => []); for (const x of environments(m)) out[x.atom].push(x); return out; };
    const a = group(ma), b = group(mb);
    return a.map(x => b.map(y => {
      const C = x.map(e => y.map(f => envCost(e, f).c)); if (x.length === 1 && y.length === 1) return C[0][0];
      const share = l => { const s = l.reduce((t, e) => t + e.mass, 0); return l.map(e => e.mass / s); };
      return emd(share(x), share(y), C).value;
    }));
  }

  /* Gromov-Wasserstein, square loss, by conditional gradient with exact line search from one starting plan.
   * With a cost M between atoms: fused GW, (1 - alpha) <M, T> + alpha GW(T). */
  function gwFrom(A, B, T, M = null, alpha = 1) {
    const n = A.length, m = B.length, p = 1 / n, q = 1 / m;
    const f1 = A.map(r => r.reduce((s, x) => s + x * x, 0) * p), f2 = B.map(r => r.reduce((s, x) => s + x * x, 0) * q);
    const mul = T => {                                   // A T B
      const X = zeros(n, m), Y = zeros(n, m);
      for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) { const a = A[i][k]; for (let j = 0; j < m; j++) X[i][j] += a * T[k][j]; }
      for (let i = 0; i < n; i++) for (let k = 0; k < m; k++) { const x = X[i][k]; for (let j = 0; j < m; j++) Y[i][j] += x * B[k][j]; }
      return Y;
    };
    const base = zeros(n, m); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) base[i][j] = f1[i] + f2[j];
    const local = X => base.map((r, i) => r.map((x, j) => x - 2 * X[i][j]));
    const dot = (P, Q) => { let s = 0; for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) s += P[i][j] * Q[i][j]; return s; };
    const total = (cost, T) => M ? (1 - alpha) * dot(M, T) + alpha * dot(cost, T) : dot(cost, T);
    let X = mul(T), cost = local(X), value = total(cost, T); const trace = [value], P = Array(n).fill(p), Q = Array(m).fill(q);
    for (let it = 0; it < 200; it++) {
      const S = emd(P, Q, cost.map((r, i) => r.map((x, j) => M ? (1 - alpha) * M[i][j] + 2 * alpha * x : 2 * x))).plan, D = S.map((r, i) => r.map((x, j) => x - T[i][j])), XD = mul(D);
      const a = -2 * alpha * dot(XD, D), b = alpha * (dot(base, D) - 4 * dot(X, D)) + (M ? (1 - alpha) * dot(M, D) : 0);
      let t = a > 0 ? Math.min(1, Math.max(0, -b / (2 * a))) : (a + b < 0 ? 1 : 0);
      if (!(t > 0)) break;
      T = T.map((r, i) => r.map((x, j) => x + t * D[i][j])); X = mul(T); cost = local(X);
      const v = total(cost, T); trace.push(v); if (value - v < 1e-10) { value = Math.min(v, value); break; } value = v;
    }
    return { value, plan: T, cost: M ? cost.map((r, i) => r.map((x, j) => (1 - alpha) * M[i][j] + alpha * x)) : cost, trace };
  }
  function gwStarts(ma, mb, envPlan, count, random) {
    const P = Array(ma.n).fill(1 / ma.n), Q = Array(mb.n).fill(1 / mb.n), out = [];
    if (envPlan) out.push(envPlan);
    out.push(P.map(p => Float64Array.from(Q, q => p * q)));
    while (out.length < count) out.push(emd(P, Q, P.map(() => Q.map(() => random()))).plan);
    return out;
  }

  // ---------------------------------------------------------------- pulses and exact dynamics
  const interp = (x, ys) => { const u = Math.min(Math.max(x, 0), 1) * (ys.length - 1), k = Math.min(ys.length - 2, Math.floor(u)); return ys[k] + (u - k) * (ys[k + 1] - ys[k]); };
  const omega = (th, x) => interp(x, [0, th[0], th[1], th[2], th[3], 0]);
  const delta = (th, x) => interp(x, th.slice(4));
  const g = r => { const x = Math.min(Math.max((G1 - r) / (G1 - G0), 0), 1); return x * x * (3 - 2 * x); };

  /* Full state vector by Strang splitting, 48 steps per pi, as in the paper. A generator: it yields its progress, so that the
   * page stays responsive, and returns the score and the excitation probability of every atom after every step. */
  function* simulate(pos, th, turns) {
    const n = pos.length, d = 1 << n, steps = 48 * turns, dt = turns * Math.PI / steps, m = matrices(pos);
    const re = new Float64Array(d), im = new Float64Array(d), E = new Float64Array(d), O = new Float64Array(d), pop = new Uint8Array(d);
    for (let z = 1; z < d; z++) {                        // add the lowest excited atom to a smaller configuration
      const i = 31 - Math.clz32(z & -z), y = z & (z - 1); let e = E[y], o = O[y] + 1;
      for (let j = i + 1; j < n; j++) if (y >> j & 1) { e += V(m.R[i][j]); o -= g(m.R[i][j]); }
      E[z] = e; O[z] = o; pop[z] = pop[y] + 1;
    }
    const fr = new Float64Array(d), fi = new Float64Array(d), hr = new Float64Array(d), hi = new Float64Array(d);
    for (let z = 0; z < d; z++) { fr[z] = Math.cos(E[z] * dt); fi[z] = -Math.sin(E[z] * dt); hr[z] = Math.cos(E[z] * dt / 2); hi[z] = -Math.sin(E[z] * dt / 2); }
    const mid = k => (k + 0.5) / steps, excite = [new Float32Array(n)], score = [0]; re[0] = 1;
    for (let k = 0; k < steps; k++) {
      const a = 0.5 * omega(th, mid(k)) * dt, c = Math.cos(a), s = Math.sin(a), last = k === steps - 1;
      for (let h = 1; h < d; h <<= 1) for (let b = 0; b < d; b += 2 * h) for (let j = b; j < b + h; j++) {
        const x = re[j], y = im[j], u = re[j + h], v = im[j + h];
        re[j] = c * x + s * v; im[j] = c * y - s * u; re[j + h] = c * u + s * y; im[j + h] = c * v - s * x;
      }
      const w = 0.5 * dt * (delta(th, mid(k)) + (last ? 0 : delta(th, mid(k + 1)))), R = last ? hr : fr, I = last ? hi : fi, cr = [], ci = [];
      for (let q = 0; q <= n; q++) { cr.push(Math.cos(w * q)); ci.push(Math.sin(w * q)); }
      const p = new Float64Array(n); let f = 0;
      for (let z = 0; z < d; z++) {
        const A = cr[pop[z]], B = ci[pop[z]], pr = R[z] * A - I[z] * B, pi = R[z] * B + I[z] * A, x = re[z], y = im[z];
        re[z] = x * pr - y * pi; im[z] = x * pi + y * pr;
        const q = x * x + y * y; f += q * O[z];
        for (let t = z; t; t &= t - 1) p[31 - Math.clz32(t & -t)] += q;
      }
      excite.push(Float32Array.from(p)); score.push(f / n);
      yield (k + 1) / steps;
    }
    const both = zeros(n, n);                            // probability that two atoms are excited together at the end
    for (let z = 0; z < d; z++) { const q = re[z] * re[z] + im[z] * im[z]; for (let s = z; s; s &= s - 1) { const i = 31 - Math.clz32(s & -s); for (let t = s & (s - 1); t; t &= t - 1) { const j = 31 - Math.clz32(t & -t); both[i][j] += q; both[j][i] += q; } } }
    return { score: score[steps], scores: score, excite, steps, both };
  }
  const run = (pos, th, turns) => { const it = simulate(pos, th, turns); let r; while (!(r = it.next()).done); return r.value; };

  /* Lay b over a so that as much mass as possible moves straight down. For display only: turning, mirroring and shifting an
   * array changes no distance. Several plans often have the same least cost; with a problem {p, q, C, a, b} (masses, costs, atom
   * of each node) the straightest of them is taken. Without one the plan T is kept. */
  const WIDTH = 0.12, straight = d2 => Math.exp(-d2 / (WIDTH * WIDTH));                          // about 0.9 um
  function lay(A, B, { problem, T, from }) {
    const move = (t, p) => [t.c * p[0] - t.s * t.f * p[1] + t.x, t.s * p[0] + t.c * t.f * p[1] + t.y], n = A.length, m = B.length;
    const off = t => { const Q = B.map(p => move(t, p)); return A.map(a => Q.map(b => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)); };
    const rate = (P, D) => { let s = 0, d = 0; for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) if (P[i][j] > 1e-12) { s += P[i][j] * straight(D[i][j]); d += P[i][j] * Math.sqrt(D[i][j]); } return s - .02 * d; };
    const fit = (P, W, f) => {                                                                  // best turn and shift for weighted links
      let w = 0, ax = 0, ay = 0, bx = 0, by = 0; const L = [];
      for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const v = P[i][j] > 1e-12 ? P[i][j] * W(i, j) : 0; if (!v) continue; L.push([i, j, v]); w += v; ax += v * A[i][0]; ay += v * A[i][1]; bx += v * B[j][0]; by += v * f * B[j][1]; }
      ax /= w; ay /= w; bx /= w; by /= w; let c = 0, s = 0;
      for (const [i, j, v] of L) { const x = B[j][0] - bx, y = f * B[j][1] - by, u = A[i][0] - ax, z = A[i][1] - ay; c += v * (u * x + z * y); s += v * (z * x - u * y); }
      const h = Math.hypot(c, s); c = h > 1e-12 ? c / h : 1; s = h > 1e-12 ? s / h : 0; return { f, c, s, x: ax - c * bx + s * by, y: ay - s * bx - c * by };
    };
    const place = P => {                                                                        // turns that make two links straight, then refined
      const L = []; for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) if (P[i][j] > 1e-12) L.push([i, j, P[i][j]]); L.sort((x, y) => y[2] - x[2]); const top = L.slice(0, 26);
      let best = null; const tryIt = t => { let s = 0; for (const [i, j, v] of L) { const b = move(t, B[j]), d2 = (A[i][0] - b[0]) ** 2 + (A[i][1] - b[1]) ** 2; s += v * (straight(d2) - .02 * Math.sqrt(d2)); } if (!best || s > best.s + 1e-9) best = { s, t }; };
      for (const f of [1, -1]) { tryIt(fit(P, () => 1, f)); for (let x = 0; x < top.length; x++) for (let y = x + 1; y < top.length; y++) { const [i, j] = top[x], [k, l] = top[y]; if (i === k || j === l) continue; tryIt(fit(P, (a, b) => (a === i && b === j) || (a === k && b === l) ? 1 / P[a][b] : 0, f)); } }
      for (let r = 0; r < 4; r++) { const D = off(best.t); tryIt(fit(P, (i, j) => straight(D[i][j]) + 1e-4, best.t.f)); }
      return best.t;
    };
    const solve = t => {
      if (!problem) return { plan: T };
      const D = off(t), { p, q, C, a, b } = problem, r = emd(p, q, C.map((row, k) => row.map((c, l) => c + 1e-6 * (1 - straight(D[a[k]][b[l]]) + .002 * D[a[k]][b[l]]))), true), plan = zeros(n, m);
      r.plan.forEach((row, k) => row.forEach((x, l) => { plan[a[k]][b[l]] += x; })); return { plan, nodes: r.plan, steps: r.steps };
    };
    const mid = X => [0, 1].map(k => mean(X.map(p => p[k]))), ca = mid(A), cb = mid(B), starts = from ? [from] : [];
    if (!from) for (const f of [1, -1]) for (let k = 0; k < (problem ? 12 : 1); k++) { const c = Math.cos(k * Math.PI / 6), s = Math.sin(k * Math.PI / 6); starts.push({ f, c, s, x: ca[0] - c * cb[0] + s * f * cb[1], y: ca[1] - s * cb[0] - c * f * cb[1] }); }
    let best = null; const seen = new Set();
    for (let t of starts) for (let r = 0; r < 4; r++) {
      const S = solve(t), id = S.plan.map(row => Array.from(row, x => x.toFixed(6)).join()).join(';'); if (seen.has(id)) break; seen.add(id);
      t = place(S.plan); const s = rate(S.plan, off(t)); if (!best || s > best.s + 1e-9) best = { ...S, s, t };
    }
    const D = off(best.t); let up = 0; best.plan.forEach((row, i) => row.forEach((x, j) => { if (D[i][j] < (1 / RB_UM) ** 2) up += x; }));
    return { ...best, points: B.map(p => move(best.t, p)), upright: up };                       // upright: mass moved by less than 1 um sideways
  }
  return { RB_UM, M, lay, PAIRS, matrices, environments, envCost, d0, d0Detail, atomCosts, w1, twoNumbers, gwFrom, gwStarts, emd, omega, delta, simulate, run, V };
})();
if (typeof module !== 'undefined') module.exports = Core;
