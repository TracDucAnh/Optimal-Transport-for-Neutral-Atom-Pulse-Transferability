"""Stage 4, new simulations on the calibration split only: size, noise, another source pulse.

  size    targets of 16, 32, 64 atoms, scored in pieces of 10 atoms, checked with 12
  noise   losses again under dephasing, laser noise and position errors
  source  another pulse of A within 1% of its best: does the decision change?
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
from atomarrays.evaluate import DATA, Split, auc, resampled_weights  # noqa: E402
from atomarrays.families import FAMILIES, draw  # noqa: E402
from atomarrays.geometry import descriptors  # noqa: E402
from atomarrays.pieces import Pieces, noisy_scores  # noqa: E402
from atomarrays.simulate import Simulator, random_pulse  # noqa: E402

OUT = DATA / "stage4" / "extra"
RECORDS = {r["id"]: r for r in load(DATA / "arrays.jsonl")}
SEED, PER_FAMILY, TAU = 41, 2, 0.05
SIZES = {16: 15, 32: 33, 64: 63}                 # size -> size used for triangles


def pulses_of(names, turns):
    out = []
    for n in names:
        z = np.load(DATA / "stage3" / f"{turns}pi" / f"opt_{n}.npz")
        out.append(z["pulse"][z["score"].argmax()])
    return out


def large_arrays():
    """New arrays from the 17 families. They belong to neither split."""
    out = []
    for n, for_triangles in SIZES.items():
        parents = []
        for f, family in enumerate(FAMILIES):
            for k in range(PER_FAMILY):
                size = for_triangles if family == "triangles" else n
                pos, params, _ = draw(family, np.random.default_rng([SEED, n, f, k]), size, parents)
                r = {"id": f"{family}-{n}-{k}", "class": FAMILIES[family][0], "size": n, "params": params,
                     "positions": pos.tolist(), **descriptors(pos)}
                out.append(r)
                if r["class"] == "regular":
                    parents.append(r)
    return out


def size_job(job):
    record, turns, names = job
    path = OUT / f"size_{turns}pi_{record['id']}.npz"
    if not path.exists():
        pulses, rng = pulses_of(names, turns), np.random.default_rng([SEED, turns, len(record["id"])])
        ten, twelve = (Pieces(record["positions"], turns * np.pi, m) for m in (10, 12))
        reuse = np.array([ten.score(p) for p in pulses])
        # Reference: best of 4 random starts and of tuning the 4 best transferred pulses
        starts = [random_pulse(rng) for _ in range(4)] + [pulses[k] for k in np.argsort(-reuse)[:4]]
        runs = [ten.optimise(s)[:2] for s in starts]
        best = max(runs, key=lambda x: x[1])
        env = Environments(np.array(record["positions"]))
        np.savez(path, reuse=reuse, reference=best[1], reuse12=[twelve.score(p) for p in pulses],
                 reference12=twelve.score(best[0]),
                 d0=[env_distance(Environments(np.array(RECORDS[s]["positions"])), env) for s in names])
    return path


def pieces_job(job):
    """Pieces of 10 against exact simulation on 12- and 14-atom targets."""
    name, turns, names, exact_loss, reference = job
    sim = Pieces(RECORDS[name]["positions"], turns * np.pi, 10)
    loss = 1 - np.array([sim.score(p) for p in pulses_of(names, turns)]) / reference
    return RECORDS[name]["n"], turns, ((loss <= TAU) == (exact_loss <= TAU)).mean(), abs(loss - exact_loss).mean()


def noise_job(job):
    name, turns, names = job
    path = OUT / f"noise_{turns}pi_{name}.npy"
    if not path.exists():
        z = np.load(DATA / "stage3" / f"{turns}pi" / f"opt_{name}.npz")
        t = np.load(DATA / "stage3" / f"{turns}pi" / f"transfer_{name}.npz")
        own = max((z, t), key=lambda x: x["score"].max())
        own = own["pulse"][own["score"].argmax()]
        rng = np.random.default_rng([SEED, turns, *RECORDS[name]["seed"]])
        f = noisy_scores(RECORDS[name]["positions"], turns * np.pi, [own, *pulses_of(names, turns)], 40, rng)
        np.save(path, 1 - f[1:] / f[0])
    return np.load(path)


def source_job(job):
    """The pulse of A within 1% of its best that lies farthest from it, on all small targets."""
    source, turns, targets, reference = job
    z = np.load(DATA / "stage3" / f"{turns}pi" / f"opt_{source}.npz")
    best, near = z["pulse"][z["score"].argmax()], z["pulse"][z["score"] >= 0.99 * z["score"].max()]
    scale = np.r_[np.ones(4), np.full(5, 8.0)]       # each parameter divided by its range
    away = np.linalg.norm((near - best) / scale, axis=1)
    if away.max() < 0.05:
        return None
    other = near[away.argmax()]
    return [1 - Simulator(RECORDS[t]["positions"], turns * np.pi).score(other) / r for t, r in zip(targets, reference)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", default=["source", "noise", "size"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split, start = Split("calibration"), time.time()
    names, res_path = list(split.sources), OUT.parent / "extra_calibration.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    small = np.flatnonzero(split.target_n <= 12)
    reference = {t: {q["target"]: q["reference"] for q in load(DATA / "stage3" / f"outcomes_{t}pi.jsonl")}
                 for t in (1, 2)}
    with Pool(args.workers) as pool:
        for t in (1, 2):
            good = split.loss[t] <= TAU
            if "source" in args.parts:
                ids = split.targets[small]
                out = pool.map(source_job, [(s, t, ids, [reference[t][i] for i in ids]) for s in names], 1)
                have = [k for k, x in enumerate(out) if x is not None]
                flip = (np.array([out[k] for k in have]).T <= TAU) != good[small][:, have]
                res[f"source_{t}pi"] = {"sources with a second pulse": len(have), "decision changes": float(flip.mean())}
            if "noise" in args.parts:
                pick = small[::2]
                noisy = np.array(pool.map(noise_job, [(split.targets[k], t, names) for k in pick], 1))
                g = noisy <= TAU
                mask = np.zeros(good.shape, bool)
                mask[pick] = True
                w = resampled_weights(mask.shape, mask, 300, np.random.default_rng(0))
                res[f"noise_{t}pi"] = {"targets": len(pick), "decision changes": float((g != good[pick]).mean()),
                                       "reusable without noise": float(good[pick].mean()), "reusable": float(g.mean())}
                for s in ("D0", "two_numbers"):
                    v = split.signal[s][pick].ravel()
                    clean = float(auc(v, good[pick].ravel(), np.ones(v.size))[0])
                    res[f"noise_{t}pi"][s] = [float(auc(v, g.ravel(), np.ones(v.size))[0]),
                                              *np.nanpercentile(auc(v, g.ravel(), w), [2.5, 97.5]), clean]
            if "size" in args.parts:
                exact = [k for n in (12, 14) for k in np.flatnonzero(split.target_n == n)[:12]]
                check = pool.map(pieces_job, [(split.targets[k], t, names, split.loss[t][k],
                                               reference[t][split.targets[k]]) for k in exact], 1)
                for n in (12, 14):
                    res[f"pieces_{t}pi_{n}"] = {"same decision": float(np.mean([c[2] for c in check if c[0] == n])),
                                                "mean error of the loss": float(np.mean([c[3] for c in check if c[0] == n]))}
                arrays = large_arrays()
                jobs = [(r, t, names) for r in sorted(arrays, key=lambda r: -r["size"])]
                paths = {j[0]["id"]: x for j, x in zip(jobs, pool.map(size_job, jobs, 1))}
                src = {k: np.array([RECORDS[s][k] for s in names]) for k in ("mean_degree", "mean_nn_distance")}
                for n in SIZES:
                    group = [r for r in arrays if r["size"] == n]
                    z = [np.load(paths[r["id"]]) for r in group]
                    loss = np.array([1 - x["reuse"] / x["reference"] for x in z])
                    loss12 = np.array([1 - x["reuse12"] / x["reference12"] for x in z])
                    dd, dn = (np.array([abs(src[k] - r[k]) for r in group]) for k in src)
                    sig = {"D0": np.array([x["d0"] for x in z]), "mean_degree": dd, "nn_distance": dn,
                           "two_numbers": dd / split.spreads["mean_degree"] + dn / split.spreads["nn_distance"]}
                    g, every = loss <= TAU, np.ones(loss.shape, bool)
                    w = resampled_weights(loss.shape, every, 300, np.random.default_rng(0))
                    res[f"size_{t}pi_{n}"] = {
                        "pairs": loss.size, "reusable": float(g.mean()),
                        "decision differs with 12-atom pieces": float((g != (loss12 <= TAU)).mean()),
                        **{s: [float(auc(v.ravel(), g.ravel(), np.ones(v.size))[0]),
                               *np.nanpercentile(auc(v.ravel(), g.ravel(), w), [2.5, 97.5])] for s, v in sig.items()}}
            print(f"{t} pi done, {(time.time() - start) / 60:.1f} min", flush=True)
            res_path.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, {a: np.round(b, 3).tolist() for a, b in v.items()})


if __name__ == "__main__":
    main()
