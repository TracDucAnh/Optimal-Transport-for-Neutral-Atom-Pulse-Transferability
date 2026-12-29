"""Stage 2: all distances for the 100 x 100 source-target pairs of each split.

Uses positions only. One file per target, so a stopped run resumes; the result is
data/stage2/distances.npz with one (target, source) matrix per split and signal.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import SPLITS, load  # noqa: E402
from atomarrays.transport import SIGNALS, Array, compare  # noqa: E402

OUT = ROOT / "data" / "stage2"
RECORDS = load(ROOT / "data" / "arrays.jsonl")
SIDE = {(s, role): [r for r in RECORDS if (r["split"], r["role"]) == (s, role)]
        for s in SPLITS for role in ("source", "target")}
SOURCES = {}


def one_target(job):
    split, t = job
    path = OUT / "rows" / f"{split}_{t}.npy"
    if not path.exists():
        if split not in SOURCES:
            SOURCES[split] = [Array(r["positions"]) for r in SIDE[split, "source"]]
        target = Array(SIDE[split, "target"][t]["positions"])
        rows = [compare(a, target, seed=[t, k]) for k, a in enumerate(SOURCES[split])]
        tmp = path.with_suffix(".part.npy")
        np.save(tmp, np.array([[r[s] for s in SIGNALS] for r in rows]))
        tmp.replace(path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    jobs = sorted(((s, t) for s in SPLITS for t in range(len(SIDE[s, "target"]))),
                  key=lambda j: -SIDE[j[0], "target"][j[1]]["n"])
    start = time.time()
    with Pool(args.workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(one_target, jobs), 1):
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} targets, {(time.time() - start) / 60:.1f} min", flush=True)
    out = {}
    for s in SPLITS:
        cube = np.array([np.load(OUT / "rows" / f"{s}_{t}.npy") for t in range(len(SIDE[s, "target"]))])
        out.update({f"{s}/{name}": cube[:, :, k] for k, name in enumerate(SIGNALS)})
        out[f"{s}/targets"] = np.array([r["id"] for r in SIDE[s, "target"]])
        out[f"{s}/sources"] = np.array([r["id"] for r in SIDE[s, "source"]])
    np.savez_compressed(OUT / "distances.npz", **out)
    print("written", OUT / "distances.npz")
