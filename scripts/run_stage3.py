"""Optimise, transfer and label. Every finished array is a file, so a stopped run resumes.

  run_stage3.py [--turns 1 2 3] [--workers 6]    simulate, then write outcomes_*.jsonl
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import outcomes  # noqa: E402
from atomarrays.dataset import load, save  # noqa: E402

RECORDS = {r["id"]: r for r in load(ROOT / "data" / "arrays.jsonl")}


def write(path, data):
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, path)


def best_pulse(folder, name):
    z = np.load(folder / f"opt_{name}.npz")
    return z["pulse"][z["score"].argmax()]


def work(job):
    kind, folder, name, turns, mine = job
    path = folder / f"{kind}_{name}.npz"
    if not path.exists():
        if kind == "opt":
            write(path, outcomes.optimise_array(RECORDS[name], turns))
        else:
            pulses = [best_pulse(folder, p["source"]) for p in mine]
            write(path, outcomes.transfer(RECORDS[name], turns, pulses, [bool(p["tuned"]) for p in mine]))
    return name


def assemble(folder, turns, by_target):
    rows = []
    for name, mine in by_target.items():
        opt, tr = np.load(folder / f"opt_{name}.npz"), np.load(folder / f"transfer_{name}.npz")
        opt = {k: opt[k] for k in opt}
        reference = max(opt["score"].max(), tr["score"].max())
        run = {int(k): t for k, t in zip(tr["tuned"], tr["trace"])}
        for k, p in enumerate(mine):
            row = {**p, "turns": turns, "reference": float(reference), "reuse_score": float(tr["reuse"][k]),
                   "loss": float(1 - tr["reuse"][k] / reference), "target_flagged": bool(opt["flagged"])}
            for tau in outcomes.TOLERANCES:
                out = outcomes.label(opt, tr["reuse"][k], reference, run.get(k), tau)
                row.update({f"{key}_{round(100 * tau)}": v for key, v in out.items()})
            rows.append(row)
    save(rows, folder.parent / f"outcomes_{turns}pi.jsonl")
    print(f"{turns} pi: {len(rows)} pairs written", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--turns", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "stage3")
    p.add_argument("--max-atoms", type=int, default=14, help="smaller arrays only, for a quick check")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pair_file = args.out / "pairs.json"
    if not pair_file.exists():
        pair_file.write_text(json.dumps(outcomes.choose_pairs(list(RECORDS.values()))))
    by_target = {}
    for q in json.loads(pair_file.read_text()):
        if max(RECORDS[q["source"]]["n"], RECORDS[q["target"]]["n"]) <= args.max_atoms:
            by_target.setdefault(q["target"], []).append(q)
    # Reverse pairs send pulses back to a source, so targets and sources can both appear here.
    names = sorted((n for n, r in RECORDS.items() if r["n"] <= args.max_atoms), key=lambda n: -RECORDS[n]["n"])
    with Pool(args.workers) as pool:
        for turns in args.turns:
            folder = args.out / f"{turns}pi"
            folder.mkdir(exist_ok=True)
            for kind, todo in (("opt", names), ("transfer", [n for n in names if n in by_target])):
                start = time.time()
                jobs = [(kind, folder, n, turns, by_target.get(n)) for n in todo]
                for k, _ in enumerate(pool.imap_unordered(work, jobs), 1):
                    if k % 20 == 0 or k == len(jobs):
                        print(f"{turns} pi {kind}: {k}/{len(jobs)}, {(time.time() - start) / 60:.1f} min", flush=True)
            assemble(folder, turns, by_target)


if __name__ == "__main__":
    main()
