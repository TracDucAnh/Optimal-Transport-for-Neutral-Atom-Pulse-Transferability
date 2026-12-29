"""200 new targets against the two stored libraries.

  run_fresh.py make       arrays, distances, frozen choices (positions only, no outcome)
  modal run scripts/modal_fresh.py          simulate, with a limit on the cost
  run_fresh.py judge      losses and comparisons, with the frozen choices

Two questions, both at 2 pi and fixed by `make` before any new outcome:
A. one pulse: how much more do the two-number rule, W1 of degrees and the generic pulse lose than D0?
B. a second candidate only when the nearest source has D0 > CUT: does it beat giving the same
   number of extra tries to targets picked at random?
"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import choose, dataset, fresh  # noqa: E402
from atomarrays.evaluate import DATA, TURNS, Split  # noqa: E402
from atomarrays.transport import Array  # noqa: E402

OUT, SEED, CUT, LIBRARIES = DATA / "fresh", 2027, 1.0, ("calibration", "test")
OLD = dataset.load(DATA / "arrays.jsonl")
SOURCES = [r for s in LIBRARIES for r in OLD if (r["split"], r["role"]) == (s, "source")]
CHOOSERS = ("D0", "two_numbers", "w1_degree", "GW")


def distance_row(job):
    t, record = job
    target = Array(record["positions"])
    return [fresh.signals(Array(s["positions"]), target, [t, k]) for k, s in enumerate(SOURCES)]


def load_signals():
    z = np.load(OUT / "distances.npz")
    out = {s: z["cube"][:, :, k] for k, s in enumerate(fresh.SIGNALS)}
    spreads = json.loads((DATA / "stage4" / "frozen.json").read_text())["spreads"]
    out["two_numbers"] = sum(out[s] / v for s, v in spreads.items())
    return out


def columns(library):
    return np.arange(100) + 100 * LIBRARIES.index(library)


def lists(signal, frozen, turns, library):
    """Ordered candidates (columns of the 200 sources) of every chooser, within one library."""
    col, at = columns(library), {r["id"]: k for k, r in enumerate(SOURCES)}
    out = {s: col[choose.nearest(signal[s][:, col])] for s in CHOOSERS}
    row = [at[i] for i in frozen["fixed"][library][str(turns)]]
    return out | {"fixed": np.tile(row, (len(signal["D0"]), 1))}


def make(workers):
    OUT.mkdir(exist_ok=True)
    if (OUT / "frozen.json").exists():
        sys.exit("already made")
    pool = dataset.generate_pool(SEED)
    kept = fresh.select(pool, [r for r in OLD if r["role"] == "target"], SEED)
    dataset.check_with_pulser(kept)
    dataset.save(kept, OUT / "arrays.jsonl")
    print(len(kept), "new targets", flush=True)
    start, rows = time.time(), []
    with Pool(workers) as p:
        for row in p.imap(distance_row, list(enumerate(kept)), 1):
            rows.append(row)
            if len(rows) % 40 == 0:
                print(f"{len(rows)} targets, {(time.time() - start) / 60:.1f} min", flush=True)
    np.savez_compressed(OUT / "distances.npz", cube=np.array(rows))
    # Each library's fixed list is made on the old targets of its own half, never on new ones.
    fixed = {}
    for s in LIBRARIES:
        old = Split(s)
        fixed[s] = {t: [str(old.sources[k]) for k in choose.fixed_list(old.loss[t])] for t in TURNS}
    (OUT / "frozen.json").write_text(json.dumps({"cut": CUT, "fixed": fixed}, indent=1))
    files = [OUT / "arrays.jsonl", OUT / "distances.npz", OUT / "frozen.json", Path(__file__),
             ROOT / "atomarrays" / "fresh.py", ROOT / "atomarrays" / "choose.py"]
    (OUT / "frozen_before_outcomes.sha256").write_text("".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n" for f in files))


def jobs():
    """(record, turns, columns to tune from): the first three of D0 and of the fixed list, else the first."""
    signal, frozen = load_signals(), json.loads((OUT / "frozen.json").read_text())
    for t in TURNS:
        every = [lists(signal, frozen, t, s) for s in LIBRARIES]
        for i, r in enumerate(dataset.load(OUT / "arrays.jsonl")):
            yield r, t, sorted({int(c) for ls in every for s, v in ls.items() for c in v[i, :3 if s in ("D0", "fixed") else 1]})


def interval(value, n, draw):
    """Value on all targets, and its 95% interval over resampled targets."""
    return [float(value(np.arange(n))), *map(float, np.percentile([value(d) for d in draw], [2.5, 97.5]))]


def second_try(first, two, far):
    """Loss of the rule, of the same number of extra tries at random, and the share of extra tries.
    Arrays are (library, target); the share is matched within each library."""
    rate = far.mean(1, keepdims=True)
    return np.where(far, two, first).mean(), (first - rate * (first - two)).mean(), rate.mean()


def judge():
    signal, frozen = load_signals(), json.loads((OUT / "frozen.json").read_text())
    records, out = dataset.load(OUT / "arrays.jsonl"), {}
    n = len(records)
    i, draw = np.arange(n), np.random.default_rng(0).integers(n, size=(5000, n))
    for t in TURNS:
        z = [np.load(OUT / "runs" / f"{t}pi_{r['id']}.npz") for r in records]
        ref = np.array([max(x["opt_score"].max(), x["tuned_score"].max(), x["reuse"].max()) for x in z])
        loss = 1 - np.array([x["reuse"] for x in z]) / ref[:, None]
        every = [lists(signal, frozen, t, s) for s in LIBRARIES]
        res = {"flagged": int(sum(bool(x["flagged"]) for x in z))}
        for k in (1, 2, 3, 5, 10):
            table = {}
            got = {s: np.array([choose.best_of(loss, ls[s], k) for ls in every]) for s in every[0]}
            for s, v in got.items():
                extra = (v - got["D0"]).mean(0)
                table[s] = {"mean_loss": float(v.mean()), "served_5": float((v <= .05).mean()), "served_2": float((v <= .02).mean()),
                            "by_library": v.mean(1).tolist(), "extra_loss_vs_D0": interval(lambda d: extra[d].mean(), n, draw)}
            if k == 1:
                table["random source"] = {"mean_loss": float(loss.mean()), "served_5": float((loss <= .05).mean()),
                                          "served_2": float((loss <= .02).mean())}
            res[f"best of {k}"] = table
        near = [ls["D0"] for ls in every]
        first, two = (np.array([choose.best_of(loss, v, k) for v in near]) for k in (1, 2))
        nearest = np.array([signal["D0"][i, v[:, 0]] for v in near])
        far = nearest > frozen["cut"]
        rule, chance, rate = second_try(first, two, far)
        res["second candidate"] = {
            "rule": rule, "same tries at random": chance, "always one": first.mean(), "always two": two.mean(), "extra tries": rate,
            "served_5": {"rule": float((np.where(far, two, first) <= .05).mean()), "one": float((first <= .05).mean()), "two": float((two <= .05).mean())},
            "random minus rule": interval(lambda d: np.subtract(*second_try(first[:, d], two[:, d], far[:, d])[1::-1]), n, draw),
            "one minus rule": interval(lambda d: (first - np.where(far, two, first))[:, d].mean(), n, draw),
            "mean loss of one pulse, near and far": [float(first[~far].mean()), float(first[far].mean())],
            "above 10%, near and far": [float((first[~far] > .1).mean()), float((first[far] > .1).mean())]}
        out[f"{t}pi"] = res
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    ci = lambda v: f"{100 * v[0]:+.2f} [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]"  # noqa: E731
    for t, res in out.items():
        print(f"\n==== {t}, {res['flagged']} flagged")
        for k in (1, 2, 3, 5, 10):
            for s, v in res[f"best of {k}"].items():
                print(f"best of {k:2d} {s:14s}{100 * v['mean_loss']:6.2f}% served {100 * v['served_5']:.1f} / {100 * v['served_2']:.1f}  "
                      + (ci(v["extra_loss_vs_D0"]) + f"  {np.round(100 * np.array(v['by_library']), 2)}" if "by_library" in v else ""))
        for k, v in res["second candidate"].items():
            print(f"   {k}: {ci(v) if ' minus ' in k else v}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("make", "judge"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    make(args.workers) if args.step == "make" else judge()
