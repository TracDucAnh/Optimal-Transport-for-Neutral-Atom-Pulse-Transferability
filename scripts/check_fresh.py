"""Does the answer on the new targets depend on near copies, on the mix of sizes, on one library, or on
which sources the library holds? Made after the outcomes were seen, so exploratory."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import dataset  # noqa: E402
from scripts.run_fresh import LIBRARIES, OLD, OUT, load_signals  # noqa: E402

signal, frozen = load_signals(), json.loads((OUT / "frozen.json").read_text())
new, src = dataset.load(OUT / "arrays.jsonl"), [r for s in LIBRARIES for r in OLD if (r["split"], r["role"]) == (s, "source")]
n = np.array([r["n"] for r in new])
old_n = np.array([r["n"] for r in OLD if r["role"] == "target"])
weight = np.array([np.mean(old_n == k) / np.mean(n == k) for k in n])
rng, i = np.random.default_rng(1), np.arange(200)
ids, out = [r["id"] for r in src], {}


def ci(x, w=None):
    w = np.ones(len(x)) if w is None else w
    d = rng.integers(len(x), size=(4000, len(x)))
    return [float(np.average(x, weights=w)), *np.percentile((x[d] * w[d]).sum(1) / w[d].sum(1), [2.5, 97.5])]


for t in (1, 2, 3):
    z = [np.load(OUT / "runs" / f"{t}pi_{r['id']}.npz") for r in new]
    loss = np.array([1 - x["reuse"] / max(x["reuse"].max(), x["opt_score"].max(), x["tuned_score"].max()) for x in z])
    assert loss.min() >= 0
    first, three, near = {}, {}, []
    for b in range(2):
        col = slice(100 * b, 100 * b + 100)
        L = loss[:, col]
        near.append(signal["D0"][:, col].min(1))
        for s in ("D0", "two_numbers", "w1_degree"):
            o = np.argsort(signal[s][:, col], 1, kind="stable")
            first.setdefault(s, []).append(L[i, o[:, 0]])
            three.setdefault(s, []).append(L[i[:, None], o[:, :3]].min(1))
        f = [ids.index(x) - 100 * b for x in frozen["fixed"][LIBRARIES[b]][str(t)][:3]]
        first.setdefault("fixed", []).append(L[:, f[0]])
        three.setdefault("fixed", []).append(L[:, f].min(1))
    near = np.array(near)
    print(f"\n{t} pi. nearest D0: median {np.median(near):.2f}, below 0.1 {np.mean(near < .1):.3f}, below 0.3 {np.mean(near < .3):.3f}")
    res = out[f"{t}pi"] = {}
    for title, got in (("one", first), ("three", three)):
        for s in ("two_numbers", "w1_degree", "fixed"):
            e = np.array(got[s]) - np.array(got["D0"])
            ok = (near >= .3).all(0)
            res[f"{title}, {s}"] = r = {"all": ci(e.mean(0)), "calibration library": ci(e[0]), "test library": ci(e[1]),
                                        "no D0 < 0.3": ci(e.mean(0)[ok]), "old mix of sizes": ci(e.mean(0), weight),
                                        "12 and 14 atoms": ci(e.mean(0)[n >= 12])}
            print(f"{title:6s}{s:12s}" + "  ".join(f"{k}: {100*v[0]:.2f} [{100*v[1]:.2f}, {100*v[2]:.2f}]" for k, v in r.items()))
    # Which sources a library holds: resample targets and sources (generic pulse as frozen).
    boot = {s: [] for s in ("two_numbers", "w1_degree")}
    for _ in range(2000):
        rows, e = rng.integers(200, size=200), {s: 0 for s in boot}
        for b in range(2):
            c = 100 * b + np.unique(rng.integers(100, size=100))
            pick = lambda s: loss[rows, c[signal[s][np.ix_(rows, c)].argmin(1)]]  # noqa: E731,B023
            d0 = pick("D0")
            for s in boot:
                e[s] += (pick(s) - d0).mean() / 2
        for s in boot:
            boot[s].append(e[s])
    for s, v in boot.items():
        res[f"one, {s}"]["sources resampled too"] = [float(np.mean(v)), *np.percentile(v, [2.5, 97.5])]
        print("   sources resampled too", s, np.round(100 * np.percentile(v, [2.5, 50, 97.5]), 2))
    d, g = np.array(first["D0"]), np.array(first["fixed"])
    print("   D0 better than generic on", (d < g).mean().round(3), "| loss above 10%: D0", (d > .1).mean(), "generic", (g > .1).mean(), "| mean by size",
          {int(k): (round(100 * d[:, n == k].mean(), 2), round(100 * g[:, n == k].mean(), 2)) for k in np.unique(n)})
(OUT / "checks.json").write_text(json.dumps(out, indent=1))
