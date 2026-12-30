"""Choosing by fused Gromov-Wasserstein (FGW), on the data already simulated. Exploratory: made after the test.

FGW puts the cost between local environments (the cost of D0) and the mismatch of all interactions (GW) in one
transport problem. Its distances of the two halves, and the ranking of their pairs, date from before the test
(stage2/distances.npz, stage4). Added here: the choice of pulses by FGW, and its distances to the further targets.
alpha = 0.5 (equal weights) is the value run_stage4.py names; 0.25 and 0.75 are reported beside it.

  run_fgw.py      writes data/fgw/further.npz and large.npz (about 40 min, once) and data/fgw/results.json
                  needs the size part of run_stage4_extra.py
"""
import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import ot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import choose, dataset  # noqa: E402
from atomarrays.envdist import M  # noqa: E402
from atomarrays.evaluate import DATA, TURNS, Split  # noqa: E402
from atomarrays.transport import ALPHAS, FGW_STARTS, GW_STARTS, Array, _best, _random_plans, atom_costs  # noqa: E402
from scripts.run_fresh import LIBRARIES, SOURCES, columns  # noqa: E402
from scripts.run_stage4_extra import OUT as SIZED, RECORDS, SIZES, large_arrays  # noqa: E402

OUT = DATA / "fgw"
SHORT = (1, 2, 3, 5, 10)


def fused(a, b, seed):
    """FGW at every alpha, with the starts and random numbers of transport.compare."""
    rng = np.random.default_rng(seed)
    cost = atom_costs(a.env[M], b.env[M])
    env_plan, product = ot.emd(a.p, b.p, cost), np.outer(a.p, b.p)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, gw_plan = _best(lambda g: ot.gromov.gromov_wasserstein2(a.K, b.K, a.p, b.p, "square_loss", G0=g, log=True),
                           [env_plan, product, *_random_plans(a, b, GW_STARTS - 2, rng)])
        plan = env_plan
        for alpha in ALPHAS:
            value, plan = _best(lambda g: ot.gromov.fused_gromov_wasserstein2(cost, a.K, b.K, a.p, b.p, "square_loss",
                                                                              alpha=alpha, G0=g, log=True),
                                [plan, env_plan, gw_plan, product, *_random_plans(a, b, FGW_STARTS - 4, rng)])
            out.append(value)
    return out


def row(job):
    t, record = job
    target = Array(record["positions"])
    return [fused(Array(s["positions"]), target, [t, k]) for k, s in enumerate(SOURCES)]


def further_distances(workers):
    path = OUT / "further.npz"
    if not path.exists():
        OUT.mkdir(exist_ok=True)
        records, start, rows = dataset.load(DATA / "fresh" / "arrays.jsonl"), time.time(), []
        with Pool(workers) as p:
            for r in p.imap(row, list(enumerate(records)), 1):
                rows.append(r)
                if len(rows) % 20 == 0:
                    print(f"{len(rows)} targets, {(time.time() - start) / 60:.1f} min", flush=True)
        np.savez_compressed(path, cube=np.array(rows), alphas=ALPHAS)
    return np.load(path)["cube"]


def large_row(job):
    i, record, names = job
    target = Array(record["positions"])
    return [fused(Array(np.array(RECORDS[s]["positions"])), target, [i, k])[ALPHAS.index(.5)] for k, s in enumerate(names)]


def large(workers):
    """Targets of 16 to 64 atoms, as run_stage5_large.py: the library of the exploration half, every pulse already scored."""
    split, arrays, path = Split("calibration"), large_arrays(), OUT / "large.npz"
    if not path.exists():
        names = list(split.sources)
        with Pool(workers) as p:
            np.savez_compressed(path, d=np.array(p.map(large_row, [(i, r, names) for i, r in enumerate(arrays)], 1)))
    fgw, size = np.load(path)["d"], np.array([r["size"] for r in arrays])
    stored = json.loads((DATA / "stage5" / "large_calibration.json").read_text())
    out = {}
    for t in (1, 2):
        z = [np.load(SIZED / f"size_{t}pi_{r['id']}.npz") for r in arrays]
        loss = 1 - np.array([x["reuse"] for x in z]) / np.array([x["reference"] for x in z])[:, None]
        lists = {"D0": choose.nearest(np.array([x["d0"] for x in z])), "FGW_0.5": choose.nearest(fgw)}
        for n in SIZES:
            rows = size == n
            res = out[f"{t}pi_{n}"] = {}
            for k in (1, 3):
                res[f"{k}, 0.05"] = table = choose.compare({s: choose.best_of(loss[rows], v[rows], k) for s, v in lists.items()}, .05)
                assert np.isclose(table["D0"]["mean_loss"], stored[f"{t}pi_{n}"]["short list"][f"{k}, 0.05"]["D0"]["mean_loss"], rtol=0, atol=1e-12)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    workers = parser.parse_args().workers
    cube = further_distances(workers)
    out = {"test": {}, "further": {}}

    # test half: as run_stage5.py, with the same resamples; D0 must come out as stored
    split = Split("test", json.loads((DATA / "stage4" / "frozen.json").read_text())["spreads"])
    stored = json.loads((DATA / "stage5" / "results_test.json").read_text())
    for t in TURNS:
        res = out["test"][f"{t}pi"] = {}
        for k in SHORT:
            got = {s: choose.best_of(split.loss[t], choose.nearest(split.signal[s]), k) for s in ("D0", *(f"FGW_{a}" for a in ALPHAS))}
            table = choose.compare(got, .05)
            assert np.isclose(table["D0"]["mean_loss"], stored[f"{t}pi"]["short list"][f"{k}, 0.05"]["D0"]["mean_loss"], rtol=0, atol=1e-12)
            res[f"best of {k}"] = table

    # further targets: as run_fresh.py judge
    records = dataset.load(DATA / "fresh" / "arrays.jsonl")
    d0 = np.load(DATA / "fresh" / "distances.npz")["cube"][:, :, 0]
    stored = json.loads((DATA / "fresh" / "results.json").read_text())
    n = len(records)
    draw = np.random.default_rng(0).integers(n, size=(5000, n))
    signal = {"D0": d0} | {f"FGW_{a}": cube[:, :, i] for i, a in enumerate(ALPHAS)}
    for t in TURNS:
        z = [np.load(DATA / "fresh" / "runs" / f"{t}pi_{r['id']}.npz") for r in records]
        ref = np.array([max(x["opt_score"].max(), x["tuned_score"].max(), x["reuse"].max()) for x in z])
        loss = 1 - np.array([x["reuse"] for x in z]) / ref[:, None]
        res = out["further"][f"{t}pi"] = {}
        for k in SHORT:
            got = {s: np.array([choose.best_of(loss, columns(lib)[choose.nearest(v[:, columns(lib)])], k) for lib in LIBRARIES])
                   for s, v in signal.items()}
            table = {}
            for s, v in got.items():
                extra = (v - got["D0"]).mean(0)
                table[s] = {"mean_loss": float(v.mean()), "served": float((v <= .05).mean()),
                            "extra_loss_vs_D0": [float(extra.mean()), *map(float, np.percentile(extra[draw].mean(1), [2.5, 97.5]))]}
            assert np.isclose(table["D0"]["mean_loss"], stored[f"{t}pi"][f"best of {k}"]["D0"]["mean_loss"], rtol=0, atol=1e-12)
            res[f"best of {k}"] = table
    out["large"] = large(workers)
    for key, res in out["large"].items():
        for k in (1, 3):
            for s, v in res[f"{k}, 0.05"].items():
                d = v["extra_loss_vs_D0"]
                print(f"large   {key} best of {k} {s:9s} loss {100 * v['mean_loss']:.2f}% served {100 * v['served']:.0f}  "
                      f"minus D0 {100 * d[0]:+.2f} [{100 * d[1]:+.2f}, {100 * d[2]:+.2f}]")
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for which, x in ((w, out[w]) for w in ("test", "further")):
        for t, res in x.items():
            for k in (1, 3):
                for s, v in res[f"best of {k}"].items():
                    d = v["extra_loss_vs_D0"]
                    print(f"{which:8s}{t} best of {k} {s:9s} loss {100 * v['mean_loss']:.2f}% served {100 * v['served']:.0f}  "
                          f"minus D0 {100 * d[0]:+.2f} [{100 * d[1]:+.2f}, {100 * d[2]:+.2f}]")


if __name__ == "__main__":
    main()
