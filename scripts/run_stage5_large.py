"""Stage 5 on targets of 16, 32 and 64 atoms (new arrays, in neither split): which stored pulse
is best, does a short list help, and does tuning repair the rest? Pieces of 10 atoms.

Needs the size part of run_stage4_extra.py. Tuning runs are kept in data/stage5/large.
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
from atomarrays import choose  # noqa: E402
from atomarrays.evaluate import DATA, Split  # noqa: E402
from atomarrays.pieces import Pieces  # noqa: E402
from atomarrays.simulate import random_pulse  # noqa: E402
from scripts.run_stage4_extra import OUT as LARGE, RECORDS, SEED, SIZES, large_arrays, pulses_of  # noqa: E402

OUT = DATA / "stage5" / "large"
PLANS = {"D0": ("D0", 1), "generic pulse": ("fixed", 1), "random source": ("random", 1),
         "D0, best of 3": ("D0", 3), "fixed list, best of 3": ("fixed", 3)}


def tune_job(job):
    """{source: trace}; the source '' stands for a random pulse."""
    record, turns, wanted = job
    path = OUT / f"{turns}pi_{record['id']}.npz"
    runs = {k[1:]: v for k, v in np.load(path).items()} if path.exists() else {}
    missing = [w for w in wanted if w not in runs]
    if missing:
        sim = Pieces(record["positions"], turns * np.pi, 10)
        for w in missing:
            rng = np.random.default_rng([SEED, turns, 5, *record["id"].encode()])
            runs[w] = sim.optimise(pulses_of([w], turns)[0] if w else random_pulse(rng))[2]
        np.savez(path, **{"_" + k: v for k, v in runs.items()})
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split, arrays, start, res = Split("calibration"), large_arrays(), time.time(), {}
    names = list(split.sources)
    src = {k: np.array([RECORDS[s][k] for s in names]) for k in ("mean_degree", "mean_nn_distance")}
    with Pool(args.workers) as pool:
        for turns in (1, 2):
            z = [np.load(LARGE / f"size_{turns}pi_{r['id']}.npz") for r in arrays]
            ref = np.array([x["reference"] for x in z])
            loss = 1 - np.array([x["reuse"] for x in z]) / ref[:, None]
            dd, dn = (np.array([abs(src[k] - r[k]) for r in arrays]) for k in src)
            two = dd / split.spreads["mean_degree"] + dn / split.spreads["nn_distance"]
            small = choose.fixed_list(split.loss[turns])     # what one would have: a list made on small arrays
            lists = {"D0": choose.nearest(np.array([x["d0"] for x in z])), "two_numbers": choose.nearest(two),
                     "fixed": np.tile(small, (len(arrays), 1))}
            same = np.zeros_like(lists["D0"])                # a stronger rival: a list made on other arrays of this size
            size = np.array([r["size"] for r in arrays])
            for n in SIZES:
                same[size == n] = choose.fixed_list_left_out(loss[size == n])
            lists["fixed, same size"] = same
            shuffled = choose.random_lists(loss.shape, 50)
            plans = {k: (shuffled[0] if c == "random" else lists[c])[:, :m] for k, (c, m) in PLANS.items()}
            wanted = [["", *sorted({names[c[i][np.argmin(loss[i, c[i]])]] for c in plans.values()})] for i in range(len(arrays))]
            order = sorted(range(len(arrays)), key=lambda i: -size[i])
            runs = dict(zip(order, pool.map(tune_job, [(arrays[i], turns, wanted[i]) for i in order], 1)))
            for n in SIZES:
                rows = np.flatnonzero(size == n)
                out = res[f"{turns}pi_{n}"] = {"short list": {}, "tune": {}}
                for tau in (0.05, 0.02):
                    for k in (1, 3, 5):
                        table = choose.compare({s: choose.best_of(loss[rows], v[rows], k) for s, v in lists.items()}, tau)
                        r = np.array([choose.best_of(loss[rows], v[rows], k) for v in shuffled])
                        table["random"] = {"mean_loss": float(r.mean()), "served": float((r <= tau).mean())}
                        out["short list"][f"{k}, {tau}"] = table
                curves = {k: [choose.progress(1 - loss[i, c[i]], runs[i][names[c[i][np.argmin(loss[i, c[i]])]]] / ref[i])
                              for i in rows] for k, c in plans.items()}
                curves["random pulse"] = [choose.progress(runs[i][""][:1] / ref[i], runs[i][""] / ref[i]) for i in rows]
                for k, c in curves.items():
                    best = np.array([b for b, _ in c])
                    out["tune"][k] = {f"loss after {m}": float(1 - best[:, m - 1].mean()) for m in (5, 10, 20)}
                    for tau in (0.05, 0.02):
                        spent, ok = np.array([choose.cost(b, m, 1 - tau) for b, m in c]).T
                        out["tune"][k][str(tau)] = {"evaluations": float(spent.mean()), "failed": float(1 - ok.mean())}
            print(f"{turns} pi done, {(time.time() - start) / 60:.1f} min", flush=True)
    (DATA / "stage5" / "large_calibration.json").write_text(json.dumps(res, indent=1))
    for key, out in res.items():
        print(f"\n=== {key} atoms")
        for title, table in out["short list"].items():
            print(f"best of {title}: " + "; ".join(
                f"{s} {100 * v['mean_loss']:.1f}% {100 * v['served']:.0f}%" + (
                    " [{:+.1f}, {:+.1f}]".format(*(100 * x for x in v["extra_loss_vs_D0"][1:])) if "extra_loss_vs_D0" in v else "")
                for s, v in table.items()))
        for k, v in out["tune"].items():
            print(f"    {k:24s} 5%: {v['0.05']['evaluations']:5.1f} ({100 * v['0.05']['failed']:.0f}% fail)   "
                  f"2%: {v['0.02']['evaluations']:5.1f} ({100 * v['0.02']['failed']:.0f}% fail)   loss after 5, 10, 20: "
                  + " ".join(f"{100 * v[f'loss after {m}']:.1f}" for m in (5, 10, 20)))


if __name__ == "__main__":
    main()
