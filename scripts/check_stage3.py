"""Stage 3: data quality on everything, outcomes on the calibration split only.

The test split stays closed until Stage 4, so nothing here relates D0 to its outcomes.
"""
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.outcomes import agree  # noqa: E402
from atomarrays.simulate import BOUNDS, K_MAX, STEPS_PER_PI, Simulator  # noqa: E402

RECORDS = {r["id"]: r for r in load(ROOT / "data" / "arrays.jsonl")}
LO, HI = np.array(BOUNDS).T


def auc(signal, good, weight=None):
    """P(signal smaller for a reusable pair), with ties counted half."""
    w = np.ones(len(good)) if weight is None else weight
    order = np.argsort(signal, kind="stable")
    s, g, w = signal[order], good[order], w[order]
    _, first = np.unique(s, return_index=True)
    a, b = np.add.reduceat(w * g, first), np.add.reduceat(w * ~g, first)
    return ((b.sum() - np.cumsum(b) + b / 2) * a).sum() / (a.sum() * b.sum()) if a.sum() and b.sum() else np.nan


def quality(turns):
    out, folder = [f"--- {turns} pi, all arrays"], ROOT / "data" / "stage3" / f"{turns}pi"
    rng, extra, flagged, capped, runs, gap, solver, bound = np.random.default_rng(turns), 0, 0, 0, 0, [], [], []
    evals = []
    for k, (name, r) in enumerate(RECORDS.items()):
        z = np.load(folder / f"opt_{name}.npz")
        score, trace, pulse = z["score"], z["trace"], z["pulse"]
        assert np.isfinite(score).all() and np.isfinite(pulse).all() and len(score) in (16, 48)
        assert np.allclose(np.nanmax(trace, 1), score) and bool(z["flagged"]) == (not agree(score))
        assert (pulse >= LO - 1e-9).all() and (pulse <= HI + 1e-9).all() and 0 < score.max() < 1
        extra += len(score) == 48
        flagged += bool(z["flagged"])
        n = np.isfinite(trace).sum(1)
        evals += list(n[:16])
        capped += (n[:16] >= K_MAX).sum()
        runs += 16
        best = pulse[score.argmax()]
        bound.append((np.isclose(best[:4], 1) | np.isclose(best[:4], 0)).mean())
        if r["n"] <= 12 and k % 8 == 0:         # recomputed here, then with 8 times finer steps
            gap.append(abs(Simulator(r["positions"], turns * np.pi).score(best) - score.max()))
            fine = Simulator(r["positions"], turns * np.pi, 8 * turns * STEPS_PER_PI).score(best)
            solver.append(abs(fine - score.max()) / fine)
    out += [f"extra starts for {extra} arrays, still flagged {flagged}; runs at the cap {capped / runs:.1%}; "
            f"evaluations per run {np.mean(evals):.0f}",
            f"recomputed on this computer: largest difference {max(gap):.1e}; "
            f"solver error median {np.median(solver):.2%}, max {max(solver):.2%}",
            f"Omega knots at a bound: {np.mean(bound):.0%}"]
    rows = load(ROOT / "data" / "stage3" / f"outcomes_{turns}pi.jsonl")
    loss = np.array([p["loss"] for p in rows])
    assert np.isfinite(loss).all() and len({(p["source"], p["target"]) for p in rows}) == len(rows)
    out.append(f"{len(rows)} pairs, {sum(bool(p['tuned']) for p in rows)} tuned; negative losses: "
               f"{(loss < -1e-9).sum()} (lowest {loss.min():.4f})")

    rows = [p for p in rows if p["split"] == "calibration"]
    loss = np.array([p["loss"] for p in rows])
    good = loss <= 0.05
    out += [f"--- {turns} pi, calibration split, {len(rows)} pairs",
            f"reusable {good.mean():.0%} (at 2%: {(loss <= .02).mean():.0%}); "
            f"loss median {np.median(loss):.1%}, 90th percentile {np.percentile(loss, 90):.1%}, max {loss.max():.0%}"]
    tuned = [p for p in rows if p["tuned"]]
    for tau in (5, 2):
        c = Counter(p[f"decision_{tau}"] for p in tuned)
        need = [p for p in tuned if p[f"decision_{tau}"] != "reuse"]
        fail = np.mean([p[f"k_tune_{tau}"] is None for p in need])
        kt = np.mean([p[f"k_tune_{tau}"] for p in need if p[f"k_tune_{tau}"]])
        out.append(f"tolerance {tau}%: {dict(c)}; tuning fails {fail:.1%}, else {kt:.1f} evaluations; "
                   f"median k_new {np.median([p[f'k_new_{tau}'] or np.inf for p in tuned]):.0f}")
    get = lambda key, side: np.array([RECORDS[p[side]][key] for p in rows])  # noqa: E731
    dd = abs(get("mean_degree", "source") - get("mean_degree", "target"))
    dn = abs(get("mean_nn_distance", "source") - get("mean_nn_distance", "target"))
    sig = {"D0": np.array([p["d0"] for p in rows]), "mean degree": dd, "nn distance": dn,
           "two numbers": dd / dd.std() + dn / dn.std()}
    alike = np.array([p["look_alike"] for p in rows])
    names, idx = np.unique([[p["source"], p["target"]] for p in rows], return_inverse=True)
    idx = idx.reshape(-1, 2)
    for title, m in (("all pairs", np.ones(len(rows), bool)), ("look-alikes", alike)):
        out.append(f"AUC, {title} ({m.sum()} pairs, {good[m].mean():.0%} reusable):")
        boot = {s: [] for s in sig}
        for _ in range(300):                    # resample arrays, never pairs
            c = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
            w = (c[idx[m, 0]] * c[idx[m, 1]]).astype(float)
            for s, v in sig.items():
                boot[s].append(auc(v[m], good[m], w))
        for s, v in sig.items():
            lo, hi = np.nanpercentile(boot[s], [2.5, 97.5])
            out.append(f"   {s:12s} {auc(v[m], good[m]):.2f} [{lo:.2f}, {hi:.2f}]")
        lo, hi = np.nanpercentile(np.array(boot["D0"]) - boot["two numbers"], [2.5, 97.5])
        out.append(f"   D0 minus two numbers: [{lo:+.2f}, {hi:+.2f}]")
    cls = get("class", "source"), get("class", "target")
    kinds = list(dict.fromkeys(r["class"] for r in RECORDS.values()))
    out.append("reusable %, source class (row) to target class (column) " + str(kinds))
    out += [f"   {a:10s}" + "".join(f"{100 * good[(cls[0] == a) & (cls[1] == b)].mean():5.0f}" for b in kinds)
            for a in kinds]
    return "\n".join(out)


if __name__ == "__main__":
    assert auc(rankdata([1, 2, 3, 4]), np.array([True, True, False, False])) == 1
    with Pool(3) as pool:
        print(*pool.imap(quality, (1, 2, 3)), sep="\n")
