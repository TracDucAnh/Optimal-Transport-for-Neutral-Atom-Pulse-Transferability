"""Exploration on the 600 arrays already seen: does the choice survive a library that was not built to be
diverse, and does D0 tell when a new pulse should be optimised?

  run_stream.py [--streams 400] [--workers 6]      writes data/stream/explore.json, about a minute

Intervals leave out one tenth of the arrays at a time (jackknife), because streams share arrays.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.envdist import Environments, env_distance  # noqa: E402
from atomarrays.stream import KINDS, LENGTH, draw_streams, run  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "data" / "stream"
RECORDS = load(DATA / "arrays.jsonl") + load(DATA / "fresh" / "arrays.jsonl")
AT, GROUPS, LIBRARY = (10, 20, 30, 50), 10, 50
G = {}


def d0_row(i):
    env = G.setdefault("env", [Environments(np.array(r["positions"])) for r in RECORDS])
    return [env_distance(env[i], env[j]) if j > i else 0.0 for j in range(len(env))]


def world():
    """Distances, losses and labels of the 600 arrays, once per process."""
    if "loss" not in G:
        z, spreads = np.load(OUT / "cross.npz"), json.loads((DATA / "stage4" / "frozen.json").read_text())["spreads"]
        assert list(z["ids"]) == [r["id"] for r in RECORDS]
        score = z["score"].transpose(1, 0, 2)                       # (turns, target, source)
        loss = 1 - score / score.max(2, keepdims=True)              # the own pulse is among the 600
        of = lambda k: np.array([r[k] for r in RECORDS])            # noqa: E731
        gap = lambda k: abs(np.subtract.outer(of(k), of(k)))        # noqa: E731
        G.update(loss=loss, own=np.diagonal(loss, axis1=1, axis2=2), family=of("family"), cls=of("class"), n=of("n"),
                 distance={"D0": np.load(OUT / "d0.npy"), "two numbers":
                           gap("mean_degree") / spreads["mean_degree"] + gap("mean_nn_distance") / spreads["nn_distance"]})
    return G


def at(points):
    """Mean loss at the asked numbers of optimisations, from (number, loss) of a sweep."""
    x, y = np.array(sorted(points)).T
    return [float(np.interp(a, x, y)) for a in AT]


def generic_after(streams, n, loss, own):
    """Optimise the first n, then always use the one of them that is best on average over these n."""
    out = np.empty(streams.shape)
    for s, row in enumerate(streams):
        best = row[:n][loss[np.ix_(row[:n], row[:n])].mean(0).argmin()]
        out[s] = np.r_[own[row[:n]], loss[row[n:], best]]
    return out.mean()


def one(job):
    """All policies for one kind of stream and one left-out tenth (-1: none)."""
    kind, group, turns, count = job
    w = world()
    loss, own, D, two = w["loss"][turns - 1], w["own"][turns - 1], w["distance"]["D0"], w["distance"]["two numbers"]
    fold = np.random.default_rng(0).permutation(len(own)) % GROUPS
    streams = draw_streams(kind, w["family"], w["cls"], w["n"], np.flatnonzero(fold != group), count,
                           np.random.default_rng([KINDS.index(kind), group + 1]))
    rng, sweep = np.random.default_rng(1), {k: [] for k in ("D0", "two numbers", "same times, another stream", "random times", "first ones",
                                                            "first ones, two numbers", "first ones, generic", "ceiling")}
    detail = []
    for q in np.r_[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0]:
        got, new = run(streams, D, loss, own, lambda t, near, lost: near > q)
        N = new.sum(1).mean()
        sweep["D0"].append((N, got.mean()))
        detail.append([float(q), float(N), float(got.mean()), float(got[~new].mean()), float((got <= .05).mean()),
                       float(new[:, :50].sum(1).mean())])
        times = np.roll(new, 1, axis=0)
        sweep["same times, another stream"].append((times.sum(1).mean(), run(streams, D, loss, own, lambda t, near, lost: times[:, t])[0].mean()))
        mixed = np.c_[new[:, :1], rng.permuted(new[:, 1:], axis=1)]
        sweep["random times"].append((N, run(streams, D, loss, own, lambda t, near, lost: mixed[:, t])[0].mean()))
    for q in np.geomspace(0.03, 4, 14):
        got, new = run(streams, two, loss, own, lambda t, near, lost: near > q)
        sweep["two numbers"].append((new.sum(1).mean(), got.mean()))
    for q in (.002, .005, .01, .02, .03, .05, .08, .15, .3):
        got, new = run(streams, D, loss, own, lambda t, near, lost: lost > q)
        sweep["ceiling"].append((new.sum(1).mean(), got.mean()))
    for n in (2, 5, 10, 15, 20, 30, 40, 50, 70, 90):
        sweep["first ones"].append((n, run(streams, D, loss, own, lambda t, near, lost: np.full(len(near), t < n))[0].mean()))
        sweep["first ones, two numbers"].append((n, run(streams, two, loss, own, lambda t, near, lost: np.full(len(near), t < n))[0].mean()))
        sweep["first ones, generic"].append((n, generic_after(streams, n, loss, own)))
    return job[:3], {k: at(v) for k, v in sweep.items()}, detail


def lopsided(job):
    """A fixed library of 50 from two families and little else, against a mixed one: other arrays as targets."""
    group, turns, count = job
    w = world()
    loss, D = w["loss"][turns - 1], w["distance"]
    fold = np.random.default_rng(0).permutation(len(loss)) % GROUPS
    usable, out = np.flatnonzero(fold != group), {}
    for kind in ("mixed", "one class"):
        rng, rows = np.random.default_rng([7, group + 1]), []
        for _ in range(count):
            c = rng.choice(np.unique(w["cls"]))
            lib = rng.permutation(usable if kind == "mixed" else usable[w["cls"][usable] == c])[:LIBRARY]
            rest = np.setdiff1d(usable, lib)
            generic = lib[loss[np.ix_(lib, lib)].mean(0).argmin()]
            got = {s: loss[rest, lib[D[s][np.ix_(rest, lib)].argmin(1)]] for s in D} | {"generic": loss[rest, generic]}
            same = w["cls"][rest] == c
            rows.append([got[s][m].mean() for s in ("D0", "two numbers", "generic") for m in (np.ones(len(rest), bool), same, ~same)])
        out[kind] = np.mean(rows, 0).tolist()
    return job[:2], out


def jack(values):
    """Estimate from all arrays and 95% interval from the ten leave-one-tenth-out values."""
    full, part = values[-1], np.array([values[g] for g in range(GROUPS)])
    half = 1.96 * np.sqrt((GROUPS - 1) / GROUPS * ((part - part.mean(0)) ** 2).sum(0))
    return np.array([full, full - half, full + half])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--streams", type=int, default=400)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    start = time.time()
    if not (OUT / "d0.npy").exists():
        with Pool(args.workers) as pool:
            half = np.array(pool.map(d0_row, range(len(RECORDS)), 5))
        np.save(OUT / "d0.npy", half + half.T)
        print(f"distances, {time.time() - start:.0f} s", flush=True)
    folds = range(-1, GROUPS)
    with Pool(args.workers) as pool:
        flow = pool.map(one, [(k, g, t, args.streams) for k in KINDS for t in (1, 2, 3) for g in folds], 1)
        fixed = pool.map(lopsided, [(g, t, args.streams) for t in (1, 2, 3) for g in folds], 1)
    part, results = {}, {"at": AT, "streams": {}, "fixed library": {}}
    for (k, g, t), sweep, detail in flow:
        part.setdefault((k, t), {})[g] = sweep
        if g == -1:
            results["streams"][f"{k}, {t}pi"] = {"loss": sweep, "D0 sweep": detail}
    f = lambda v: f"{100 * v[0]:5.2f} [{100 * v[1]:5.2f},{100 * v[2]:5.2f}]"  # noqa: E731
    for (k, t), by in part.items():
        print(f"\n{k}, {t} pi: mean loss (%) at {AT} optimisations out of {LENGTH}, and loss minus D0")
        extra = {}
        for s in by[-1]:
            e = jack({g: np.array(v[s]) - np.array(v["D0"]) for g, v in by.items()})
            extra[s] = e.T.tolist()
            print(f"  {s:28s}" + " ".join(f"{100 * x:5.2f}" for x in by[-1][s]) + "   " + "  ".join(f(x) for x in e.T))
        results["streams"][f"{k}, {t}pi"]["minus D0"] = extra
    print("\nfixed library of 50: loss on all other arrays | same class | other classes, for D0, two numbers, generic")
    for t in (1, 2, 3):
        by = {g: v for (g, u), v in fixed if u == t}
        for kind in ("mixed", "one class"):
            v = {g: np.array(x[kind]).reshape(3, 3) for g, x in by.items()}
            e = jack({g: x - x[0] for g, x in v.items()})
            results["fixed library"][f"{kind}, {t}pi"] = {"loss": v[-1].tolist(), "minus D0": e.tolist()}
            print(f"  {t} pi {kind:10s}", np.round(100 * v[-1], 2).tolist(), "| two numbers minus D0:", " ".join(f(e[:, 1, c]) for c in range(3)),
                  "| generic minus D0:", " ".join(f(e[:, 2, c]) for c in range(3)))
    (OUT / "explore.json").write_text(json.dumps(results, indent=1))
    print(f"{time.time() - start:.0f} s")
