"""Do the reported numbers reflect how well the method works? Imports nothing from atomarrays/ or scripts/.

  evaluation.py            about a minute; writes validation/evaluation.json

Reads positions, stored optimisation runs and the score of every pulse on every array. Distances, choices, costs and
intervals are written again here from the definitions in the paper, then compared with the reported results.
"""
import hashlib
import json
from itertools import combinations, permutations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
DATA, TURNS, DRAWS = ROOT / "data", (1, 2, 3), 4000
lines = lambda p: [json.loads(x) for x in open(p)]  # noqa: E731
OLD, NEW = lines(DATA / "arrays.jsonl"), lines(DATA / "fresh" / "arrays.jsonl")
PART = {(s, r): [x for x in OLD if (x["split"], x["role"]) == (s, r)] for s in ("calibration", "test") for r in ("source", "target")}
PERMS = np.array(list(permutations(range(1, 6))))
PAIRS = np.array(list(combinations(range(6), 2)))
FULL = np.c_[np.zeros(120, int), PERMS]


# ---------------------------------------------------------------- distances, from equations (4) and (5)
def matrix(r):
    p = np.array(r["positions"])
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(2))
    return 1 / (1 + d**6), d


def environments(r):
    """{upper triangle of K, same for all orders of the outer atoms: mass}."""
    K, d = matrix(r)
    n, out = len(K), {}
    for i in range(n):
        near = sorted((d[i, j], j) for j in range(n) if j != i)
        last = near[4][0]
        sure, tied = [j for x, j in near if x < last - 1e-6], [j for x, j in near if abs(x - last) <= 1e-6]
        choices = list(combinations(tied, 5 - len(sure)))
        for c in choices:
            block = K[np.ix_([i, *sure, *c], [i, *sure, *c])]
            every = block[FULL[:, PAIRS[:, 0]], FULL[:, PAIRS[:, 1]]]
            key = min(map(tuple, np.round(every, 6)))
            out[key] = out.get(key, 0) + 1 / n / len(choices)
    return np.array(list(out)), np.array(list(out.values()))


def weight(e):
    c = np.c_[np.ones(len(e)), e[:, :5]]                       # K of the centre with itself (1) and with atoms 1 to 5
    return np.maximum(c[:, PAIRS[:, 0]], c[:, PAIRS[:, 1]])


INDEX = {tuple(p): k for k, p in enumerate(PAIRS)}
MOVE = np.array([[INDEX[tuple(sorted((s[a], s[b])))] for a, b in PAIRS] for s in FULL])      # pairs under each order


def d0(a, b):
    (x, p), (y, q) = a, b
    wx, wy = weight(x)[:, None, None], weight(y)[:, MOVE][None]
    cost = (np.maximum(wx, wy) * abs(x[:, None, None] - y[:, MOVE][None])).sum(3).min(2)
    n, m = cost.shape
    A = np.zeros((n + m, n * m))
    for i in range(n):
        A[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        A[n + j, j::m] = 1
    return linprog(cost.ravel(), A_eq=A[:-1], b_eq=np.r_[p, q][:-1] / np.r_[np.full(n, p.sum()), np.full(m, q.sum())][:-1], method="highs").fun


def bound(a, b):
    """Below D0: pairs with the centre have weight 1, and transport cannot cost less than the difference of means."""
    f = lambda e: e[1] @ np.sort(e[0][:, :5], axis=1)  # noqa: E731
    return abs(f(a) - f(b)).sum()


def row(job):
    """D0 from one array to many; pairs whose lower bound is above `limit` are left at infinity."""
    a, many, limit = job
    return [d0(a, b) if bound(a, b) < limit else np.inf for b in many]


def simple(targets, sources):
    f = lambda rs: [(K.sum(1) - 1, (d + 99 * np.eye(len(d))).min(1).mean()) for K, d in map(matrix, rs)]  # noqa: E731
    a, b = f(targets), f(sources)
    return (np.array([[wasserstein_distance(x[0], y[0]) for y in b] for x in a]),
            np.array([[abs(x[0].mean() - y[0].mean()) for y in b] for x in a]), np.array([[abs(x[1] - y[1]) for y in b] for x in a]))


def gw_job(job):
    import ot
    a, b, seed = job
    (K, _), (L, _), rng = matrix(a), matrix(b), np.random.default_rng([seed, 77])
    p, q = np.full(len(K), 1 / len(K)), np.full(len(L), 1 / len(L))
    return min(float(ot.gromov.gromov_wasserstein2(K, L, p, q, "square_loss", G0=ot.emd(p, q, rng.random((len(p), len(q)))))) for _ in range(100))


# ---------------------------------------------------------------- outcomes, from the runs
def reference(r, t):
    """(best score from random starts, best score from any start), traces by source, traces of random starts."""
    if r["split"] == "fresh":
        z = np.load(DATA / "fresh" / "runs" / f"{t}pi_{r['id']}.npz")
        return z["opt_score"].max(), max(z["opt_score"].max(), z["tuned_score"].max(), z["reuse"].max())
    a, b = (np.load(DATA / "stage3" / f"{t}pi" / f"{k}_{r['id']}.npz") for k in ("opt", "transfer"))
    return a["score"].max(), max(a["score"].max(), b["score"].max())


def pick(signal, k, present=None):
    """Columns of the k smallest, optionally among the columns present."""
    s = signal if present is None else np.where(present, signal, np.inf)
    return np.argsort(s, axis=1, kind="stable")[:, :k]


def best(loss, columns):
    return np.take_along_axis(loss, columns, 1).min(1)


def generic(loss, k, w=None, present=None):
    """Greedy list of k columns with the smallest (weighted) mean of the best loss."""
    w = np.ones(len(loss)) if w is None else w
    so_far, out = np.full(len(loss), np.inf), []
    for _ in range(k):
        m = w @ np.minimum(loss, so_far[:, None])
        if present is not None:
            m = np.where(present, m, np.inf)
        m[out] = np.inf
        out.append(int(np.argmin(m)))
        so_far = np.minimum(so_far, loss[:, out[-1]])
    return out


def quantiles(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def main():
    out = {}
    fresh, everyone = NEW, OLD + NEW
    at = {r["id"]: k for k, r in enumerate(everyone)}
    ix = lambda rs: np.array([at[r["id"]] for r in rs])  # noqa: E731
    src = {s: PART[s, "source"] for s in ("calibration", "test")}
    tgt = {s: PART[s, "target"] for s in ("calibration", "test")} | {"further": fresh}
    with Pool(6) as pool:
        env = pool.map(environments, everyone, 10)
        E = lambda rs: [env[k] for k in ix(rs)]  # noqa: E731
        both = src["calibration"] + src["test"]
        jobs = [(e, E(src["test"]), np.inf) for e in E(tgt["test"])] + [(e, E(both), np.inf) for e in E(fresh)]
        got = pool.map(row, jobs, 2)
        D = {"test": np.array(got[:100]), "further": np.array(got[100:])}
        halves = [src[s] + tgt[s] for s in ("calibration", "test")]
        cross = np.array(pool.map(row, [(e, E(halves[1]), .5) for e in E(halves[0])], 2))
        old_targets = tgt["calibration"] + tgt["test"]
        late = np.array(pool.map(row, [(e, E(old_targets), .5) for e in E(fresh)], 2))
        rng = np.random.default_rng(5)
        some = [(int(a), int(b)) for a, b in rng.integers(100, size=(60, 2))]
        gw = pool.map(gw_job, [(tgt["test"][a], src["test"][b], k) for k, (a, b) in enumerate(some)], 1)

    # ------------------------------------------------ 1. halves and leaks
    ids = [{r["id"] for r in h} for h in halves]
    root = [{r["parent"] or r["id"] for r in h} for h in halves]
    gap = np.full((200, 200), np.inf)                          # sorted pair distances: arrays of one size only
    side = [[np.sort(matrix(r)[1][np.triu_indices(r["n"], 1)]) for r in h] for h in halves]
    for i, a in enumerate(side[0]):
        for j, b in enumerate(side[1]):
            if len(a) == len(b):
                gap[i, j] = abs(a - b).max()
    inside = pick(D["test"], 1)[:, 0]
    i, j = np.unravel_index(np.argsort(gap, axis=None)[:5], gap.shape)
    closest = [f"{halves[0][a]['id']} ({halves[0][a]['role']}) / {halves[1][b]['id']} ({halves[1][b]['role']}): {gap[a, b] / 2 * 7.2:.2f} um, D0 {cross[a, b]:.2f}" for a, b in zip(i, j)]
    held = [x.split() for x in open(DATA / "stage4" / "frozen_before_test.sha256")]
    held = [hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h for h, f in held if f.startswith("data/")]
    out["1 halves"] = {
        "data files with a hash recorded before the test, unchanged": [len(held), sum(held)],
        "arrays in both halves": len(ids[0] & ids[1]), "displaced lattices whose parent, or a sibling, is in the other half": len(root[0] & root[1]),
        "smallest D0 between the halves": float(cross.min()), "pairs between the halves with D0 < 0.1, < 0.3": [int((cross < x).sum()) for x in (.1, .3)],
        "arrays of one size, smallest possible displacement of the worst atom that maps one onto the other, um (lower bound)": float(gap.min() / 2 * 7.2),
        "the five closest by this measure": closest, "pairs below 0.25 um": int((gap / 2 * 7.2 < .25).sum()),
        "families in both halves": len({r["family"] for r in halves[0]} & {r["family"] for r in halves[1]}),
        "smallest D0 of a further target to an earlier target": float(late.min()),
        "test targets with a library array within 0.1, 0.3": [int((D["test"].min(1) < x).sum()) for x in (.1, .3)],
        "test targets whose nearest array is of their own family": int(sum(src["test"][k]["family"] == r["family"] for k, r in zip(inside, tgt["test"])))}

    # ------------------------------------------------ 2. distances again
    z, zf = np.load(DATA / "stage2" / "distances.npz"), np.load(DATA / "fresh" / "distances.npz")["cube"]
    w1, deg, nn = simple(tgt["test"], src["test"])
    w1f, degf, nnf = simple(fresh, both)
    _, dc, nc = simple(tgt["calibration"], src["calibration"])
    two = lambda a, b: a / dc.std() + b / nc.std()  # noqa: E731
    S = {"test": {"D0": D["test"], "w1_degree": w1, "two_numbers": two(deg, nn), "GW": z["test/GW"]},
         "further": {"D0": D["further"], "w1_degree": w1f, "two_numbers": two(degf, nnf), "GW": zf[:, :, 1]}}
    gap_gw = np.array([z["test/GW"][a, b] - g for (a, b), g in zip(some, gw)])
    out["2 distances"] = {
        "D0, pairs recomputed": int(D["test"].size + D["further"].size),
        "D0, largest difference": float(max(abs(D["test"] - z["test/D0"]).max(), abs(D["further"] - zf[:, :, 0]).max())),
        "W1 of degrees, largest difference": float(max(abs(w1 - z["test/w1_degree"]).max(), abs(w1f - zf[:, :, 4]).max())),
        "GW, 60 pairs, 100 other starts: stored value higher than ours, equal, lower": [int(x) for x in (np.sum(gap_gw > 1e-6), np.sum(abs(gap_gw) <= 1e-6), np.sum(gap_gw < -1e-6))],
        "GW: median value, largest excess of the stored value": [float(np.median(gw)), float(gap_gw.max())]}

    # ------------------------------------------------ 3. choices again
    c = np.load(DATA / "stream" / "cross.npz")
    assert list(c["ids"]) == [r["id"] for r in everyone] or set(c["ids"]) == set(at)
    order = np.array([list(c["ids"]).index(r["id"]) for r in everyone])
    score = c["score"][order][:, :, order]                     # array, duration, pulse
    refs = np.array([[reference(r, t) for t in TURNS] if r["role"] == "target" else [(np.nan,) * 2] * 3 for r in everyone])
    L = lambda rows, cols, t, which=1: 1 - score[np.ix_(ix(rows), [t - 1], ix(cols))][:, 0] / refs[ix(rows), t - 1, which][:, None]  # noqa: E731
    T5, FR = json.loads((DATA / "stage5" / "results_test.json").read_text()), json.loads((DATA / "fresh" / "results.json").read_text())
    names, worst = ("D0", "w1_degree", "two_numbers", "GW"), 0
    table, V, checked = {}, {}, 0
    for t in TURNS:
        for which in (1, 0):
            lt = {s: L(tgt[s], src[s], t, which) for s in ("calibration", "test")}
            for k in (1, 2, 3, 5, 10):
                v = {m: best(lt["test"], pick(S["test"][m], k)) for m in names}
                g = generic(lt["calibration"], k)
                v["fixed"] = L(tgt["test"], src["calibration"], t, which)[:, g].min(1)
                f = {m: np.mean([best(L(fresh, src[s], t, which), pick(S["further"][m][:, h], k)) for s, h in (("calibration", slice(0, 100)), ("test", slice(100, 200)))], 0) for m in names}
                f["fixed"] = np.mean([L(fresh, src[s], t, which)[:, generic(lt[s], k)].min(1) for s in lt], 0)
                if which:
                    V[t, k] = {"test": v, "further": f}
                    for m in (*names, "fixed"):
                        a = T5[f"{t}pi"]["short list"][f"{k}, 0.05"][m]["mean_loss"], FR[f"{t}pi"][f"best of {k}"][m]["mean_loss"]
                        worst, checked = max(worst, abs(a[0] - v[m].mean()), abs(a[1] - f[m].mean())), checked + 2
                    if k in (1, 3):
                        # the fixed list made with the test library and the other test targets: more than a user would have
                        left = [generic(np.delete(lt["test"], i, 0), k) for i in range(100)]
                        table[f"{t}pi, best of {k}, test: list made from the other test targets, minus D0"] = float(100 * (np.mean([lt["test"][i, g].min() for i, g in enumerate(left)]) - v["D0"].mean()))
                elif k in (1, 3):
                    table[f"{t}pi, best of {k}: rivals minus D0 if the reference comes from random starts only, points (test, further)"] = {
                        m: [float(100 * (x[m] - x["D0"]).mean()) for x in (v, f)] for m in (*names[1:], "fixed")}
    out["3 choices"] = {"mean losses recomputed": checked, "largest difference to the reported means, points": 100 * worst, **table}

    # ------------------------------------------------ 4. costs
    cost, frozen = {}, json.loads((DATA / "stage5" / "frozen5.json").read_text())
    for t in TURNS:
        lt, order_of = L(tgt["test"], src["test"], t), {}
        for x in lines(DATA / "stage3" / f"outcomes_{t}pi.jsonl"):
            order_of.setdefault(x["target"], []).append(x["source"])
        near = pick(S["test"]["D0"], 3)
        ext = L(tgt["test"], src["calibration"], t)
        g = [[r["id"] for r in src["calibration"]].index(x) for x in frozen[str(t)][:3]]
        plans = {"D0, best of 3": [([src["test"][j]["id"] for j in near[i]], lt[i, near[i]]) for i in range(100)],
                 "D0": [([src["test"][near[i, 0]]["id"]], lt[i, near[i, :1]]) for i in range(100)],
                 "generic pulse": [([frozen[str(t)][0]], ext[i, g[:1]]) for i in range(100)],
                 "fixed list, best of 3": [(frozen[str(t)][:3], ext[i, g]) for i in range(100)]}
        after, spent = {}, {}
        for title, plan in plans.items():
            curve, used = [], []
            for r, (who, lo) in zip(tgt["test"], plan):
                z3 = np.load(DATA / "stage3" / f"{t}pi" / f"transfer_{r['id']}.npz")
                trace = {order_of[r["id"]][k]: x for k, x in zip(z3["tuned"], z3["trace"])}
                more = DATA / "stage5" / "tune" / f"{t}pi_{r['id']}.npz"
                if who[int(np.argmin(lo))] not in trace:
                    trace = dict(np.load(more))
                run = trace[who[int(np.argmin(lo))]]
                losses = [*lo, *(1 - run[np.isfinite(run)][1:] / refs[at[r["id"]], t - 1, 1])][:160]      # one entry per evaluation paid for
                hit = [i for i, x in enumerate(losses) if x <= .05]
                used.append(hit[0] + 1 if hit else len(losses))
                curve.append([min(losses[:k]) for k in (1, 3, 5, 10)])
            after[title], spent[title] = np.array(curve), float(np.mean(used))
        reported = T5[f"{t}pi"]["tune"]
        draw = np.random.default_rng(9).integers(100, size=(DRAWS, 100))
        diff = lambda a, b, k: [float(100 * (after[a] - after[b])[:, k].mean()), *(100 * np.array(quantiles((after[a] - after[b])[:, k][draw].mean(1))))]  # noqa: E731,B023
        cost[f"{t}pi"] = {"evaluations to 5%, recomputed and reported": {m: [x, reported[m]["0.05"]["evaluations"]] for m, x in spent.items()},
                          "mean loss after 1, 3, 5, 10 evaluations, %": {m: (100 * x.mean(0)).round(2).tolist() for m, x in after.items()},
                          "after 3 evaluations, minus three nearest: nearest pulse tuned; generic pulse tuned": [diff("D0", "D0, best of 3", 1), diff("generic pulse", "D0, best of 3", 1)]}
    out["4 costs, test half"] = cost

    # ------------------------------------------------ 5. intervals
    res, rng = {}, np.random.default_rng(11)
    fam = {"test": np.array([r["family"] for r in tgt["test"]]), "further": np.array([r["family"] for r in fresh])}
    count = lambda n: np.bincount(rng.integers(n, size=n), minlength=n)  # noqa: E731
    for t in TURNS:
        cal = {s: L(tgt[s], src[s], t) for s in ("calibration", "test")}
        far = {s: L(fresh, src[s], t) for s in cal}
        ext = L(tgt["test"], src["calibration"], t)
        for k in (1, 3):
            boot = {(p, m): [] for p in ("test", "further") for m in (*names[1:], "fixed")}
            for _ in range(1000):                              # targets, sources, and what the fixed list was made from
                w = {s: (count(100), count(100) > 0) for s in cal}
                lists = {s: generic(cal[s], k, *w[s]) for s in cal}
                wt = count(100)
                mine = {m: best(cal["test"], pick(S["test"][m], k, w["test"][1])) for m in names} | {"fixed": ext[:, lists["calibration"]].min(1)}
                wf = count(200)
                new = {m: np.mean([best(far[s], pick(S["further"][m][:, h], k, w[s][1])) for s, h in (("calibration", slice(0, 100)), ("test", slice(100, 200)))], 0) for m in names}
                new["fixed"] = np.mean([far[s][:, lists[s]].min(1) for s in cal], 0)
                for (p, m), v in boot.items():
                    x, y = (mine, wt) if p == "test" else (new, wf)
                    v.append(float((x[m] - x["D0"]) @ y / y.sum()))
            for p in ("test", "further"):
                for m in (*names[1:], "fixed"):
                    x = V[t, k][p][m] - V[t, k][p]["D0"]
                    n = len(x)
                    old = (T5[f"{t}pi"]["short list"][f"{k}, 0.05"] if p == "test" else FR[f"{t}pi"][f"best of {k}"])[m]["extra_loss_vs_D0"]
                    groups = [x[fam[p] == f] for f in sorted(set(fam[p]))]
                    total, size = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
                    d = rng.integers(len(groups), size=(DRAWS, len(groups)))
                    res[f"{t}pi, best of {k}, {p}, {m}"] = {
                        "mean": float(100 * x.mean()), "reported": [100 * v for v in old],
                        "targets": [100 * v for v in quantiles(x[rng.integers(n, size=(DRAWS, n))].mean(1))],
                        "targets and sources": [100 * v for v in quantiles(boot[p, m])],
                        "whole families of targets": [100 * v for v in quantiles(total[d].sum(1) / size[d].sum(1))]}
    out["5 intervals, points"] = res
    new = {"compared": len(res), "largest difference of an end of the reported intervals": max(abs(a - b) for v in res.values() for a, b in zip(v["targets"], v["reported"][1:]))}
    clear = lambda v: v[0] > 0 or v[1] < 0  # noqa: E731
    new["interval excludes 0: reported, targets and sources, families"] = [sum(clear(v["reported"][1:]) for v in res.values()), *(sum(clear(v[k]) for v in res.values()) for k in ("targets and sources", "whole families of targets"))]
    new["excludes 0 as reported but not in both wider ones"] = [k for k, v in res.items() if clear(v["reported"][1:]) and not (clear(v["targets and sources"]) and clear(v["whole families of targets"]))]
    cover = {}
    for p, n in (("test", 100), ("further", 200)):             # the observed differences taken as the truth
        x = V[2, 1][p]["fixed"] - V[2, 1][p]["D0"]
        hits = 0
        for _ in range(2000):
            s = x[rng.integers(len(x), size=n)]
            lo, hi = np.percentile(s[rng.integers(n, size=(500, n))].mean(1), [2.5, 97.5])
            hits += lo <= x.mean() <= hi
        cover[p] = hits / 2000
    new["share of 95% intervals over targets that hold the truth, simulated, generic pulse at 2 pi"] = cover
    out["5 summary"] = new

    # AUC on look-alike pairs: D0 against W1 of degrees, targets and sources resampled, or targets only
    T4, auc = json.loads((DATA / "stage4" / "results_test.json").read_text()), {}
    alike = (deg <= .3) & (nn <= .05)
    a, b = np.nonzero(alike)
    for t in TURNS:
        good = L(tgt["test"], src["test"], t)[a, b] <= .05
        wins = {m: np.sign(S["test"][m][a, b][~good] - S["test"][m][a, b][good][:, None]) / 2 + .5 for m in ("D0", "w1_degree")}
        difference = wins["D0"] - wins["w1_degree"]
        got = {"targets and sources": [], "targets": []}
        for _ in range(1000):
            wt, ws = count(100), count(100)
            for key, w in (("targets and sources", wt[a] * ws[b]), ("targets", wt[a])):
                got[key].append(w[good] @ difference @ w[~good] / w[good].sum() / w[~good].sum())
        auc[f"{t}pi"] = {"pairs": len(a), "mean": float(difference.mean()), "reported": T4[f"{t}pi_0.05"]["difference"]["look-alike"]["D0 - w1_degree"], **{k: quantiles(v) for k, v in got.items()}}
    out["5 AUC on look-alike pairs, D0 minus W1 of degrees"] = auc

    # ------------------------------------------------ 6. does closeness to the other half, or to the own family, carry the result?
    sub = {}
    fs, ft = np.array([r["family"] for r in src["test"]]), fam["test"]
    f2 = np.array([r["family"] for r in both])
    for t in TURNS:
        near = np.minimum(cross[:, 100:].min(0), 9)            # nearest exploration array of each test target
        x = V[t, 1]["test"]
        half = near > np.median(near)
        lt, lf = L(tgt["test"], src["test"], t), [L(fresh, src[s], t) for s in cal]
        other = {m: best(lt, pick(np.where(ft[:, None] != fs, S["test"][m], np.inf), 1)) for m in names} | {"fixed": x["fixed"]}
        otherf = {m: np.mean([best(q, pick(np.where(fam["further"][:, None] != f2[h], S["further"][m][:, h], np.inf), 1)) for q, h in zip(lf, (slice(0, 100), slice(100, 200)))], 0) for m in names} | {"fixed": V[t, 1]["further"]["fixed"]}
        ci = lambda v: [float(100 * v.mean()), *(100 * np.array(quantiles(v[rng.integers(len(v), size=(DRAWS, len(v)))].mean(1))))]  # noqa: E731
        sub[f"{t}pi, one pulse: rivals minus D0, points"] = {
            m: {"test targets far from / near to the exploration half": [ci((x[m] - x["D0"])[q]) for q in (half, ~half)],
                "sources of the target's own family removed (test, further)": [ci(y[m] - y["D0"]) for y in (other, otherf)]} for m in (*names[1:], "fixed")}
    out["6 dependence on similar arrays"] = sub
    (ROOT / "validation" / "evaluation.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print("==", k)
        for a, b in v.items():
            print("  ", a, json.dumps(b if not isinstance(b, dict) or "mean" not in b else {i: np.round(j, 2).tolist() for i, j in b.items()}))


if __name__ == "__main__":
    main()
