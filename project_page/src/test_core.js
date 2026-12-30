// The browser code against the stored results of the Python code:  python scripts/build_project_page.py --data > d.json; node test_core.js d.json
const C = require('./core.js'), A = JSON.parse(require('fs').readFileSync(process.argv[2]));
// the test half, whose D0 and GW are stored: 100 targets and 100 sources
const raw = Buffer.from(A.loss, 'base64'), N = A.arrays.length, pick = k => A.test[k].map(i => A.arrays[i]);
const D = { targets: pick('targets'), sources: pick('sources'), d0: A.test.d0, gw: A.test.gw, fgw: A.test.fgw,
  loss: [0, 1, 2].map(t => A.test.targets.map(i => A.test.sources.map(j => raw.readInt16LE(2 * ((t * N + i) * N + j)) / 1e4))) }, S = D.sources;
const now = () => performance.now();
let t = now(), worst = 0, slow = 0;
const mt = D.targets.map(x => C.matrices(x.p)), ms = D.sources.map(x => C.matrices(x.p)), es = ms.map(m => C.environments(m, true));
D.targets.forEach((_, i) => { const a = now(), e = C.environments(mt[i], true); S.forEach((_, j) => { worst = Math.max(worst, Math.abs(C.d0(e, es[j]) - D.d0[i][j])); }); slow = Math.max(slow, now() - a); });
console.log('D0, 10000 pairs: largest difference', worst, '; slowest ranking of 100 arrays', slow.toFixed(0), 'ms');
let detail = 0, marg = 0, replay = 0;
for (let i = 0; i < 100; i += 3) for (let j = 0; j < 100; j += 17) {
  const r = C.d0Detail(mt[i], ms[j]); detail = Math.max(detail, Math.abs(r.value - D.d0[i][j]));
  r.plan.forEach(row => { marg = Math.max(marg, Math.abs(row.reduce((a, b) => a + b, 0) - 1 / mt[i].n)); });
  const P = r.plan.map(row => row.map(() => 0)); r.steps.forEach(s => s.forEach(([a, b, f]) => { P[a][b] += f; }));
  P.forEach((row, a) => row.forEach((x, b) => { replay = Math.max(replay, Math.abs(x - r.plan[a][b])); }));
  let s = 0; r.plan.forEach((row, a) => row.forEach((x, b) => { s += x * r.cost[a][b]; })); detail = Math.max(detail, Math.abs(s - r.value));
}
console.log('atom-level D0: largest difference', detail, '; row sums', marg, '; replayed steps', replay);
let seed = 1; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, diff = [];
t = now(); let runs = 0;
for (let i = 0; i < 100; i += 5) for (let j = 0; j < 100; j += 13) {
  const env = C.d0Detail(mt[i], ms[j]).plan, v = Math.min(...C.gwStarts(mt[i], ms[j], env, 40, rnd).map(T => C.gwFrom(mt[i].K, ms[j].K, T).value)); runs++; diff.push(v - D.gw[i][j]);
}
diff.sort((a, b) => a - b); console.log('GW, 40 starts against 200 stored: lowest, median, 90%, highest', [0, .5, .9, 1].map(q => diff[Math.floor(q * (diff.length - 1))].toExponential(1)), ((now() - t) / runs).toFixed(0), 'ms each');
const off = [];
t = now(); let pairs = 0;
for (let i = 0; i < 100; i += 5) for (let j = 0; j < 100; j += 13) {
  const cost = C.atomCosts(mt[i], ms[j]), env = C.d0Detail(mt[i], ms[j]).plan;
  off.push(Math.min(...C.gwStarts(mt[i], ms[j], env, 8, rnd).map(T => C.gwFrom(mt[i].K, ms[j].K, T, cost, .5).value)) - D.fgw[i][j]); pairs++;
}
off.sort((a, b) => a - b); console.log('FGW, 8 starts against 20 stored: lowest, median, 90%, highest', [0, .5, .9, 1].map(q => off[Math.floor(q * (off.length - 1))].toExponential(1)), ((now() - t) / pairs).toFixed(0), 'ms each');
let sim = 0, own = 0, longest = 0;
for (let k = 0; k < 24; k++) for (const T of [1, 2, 3]) {
  const i = (k * 4 + T) % 100, j = (k * 29 + T) % D.sources.length, a = now(), r = C.run(D.targets[i].p, D.sources[j].u[T - 1], T); longest = Math.max(longest, now() - a);
  sim = Math.max(sim, Math.abs(1 - r.score / D.targets[i].r[T - 1] - D.loss[T - 1][i][j]));
  own = Math.max(own, C.run(D.targets[i].p, D.targets[i].u[T - 1], T).score - D.targets[i].r[T - 1]);
}
console.log('loss of 72 transfers: largest difference', sim, '; own pulse above reference by at most', own, '; longest run', longest.toFixed(0), 'ms');
