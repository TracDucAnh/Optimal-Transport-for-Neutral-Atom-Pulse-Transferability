"""Stage 6, second look: two arrays under the same pulse. Does the difference in excitation grow with D0?

Shots are paired across the whole range of filling, using the loading only. Counting noise adds the same amount
to (difference)^2 at every distance, about 2 p (1-p) / atoms, and is estimated from the predicted rates.
Descriptive: no criterion rests on it. Uses the choosing part unless --open-locked.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import grid  # noqa: E402
from atomarrays.envdist import Environments, env_distance  # noqa: E402
from scripts.run_stage6 import DATA, shots_of  # noqa: E402

RB = (grid.C6 / grid.RABI.mean()) ** (1 / 6)            # um


def distance(pair):
    a, b = (Environments(grid.positions(s) / RB) for s in pair)
    return env_distance(a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-locked", action="store_true")
    parser.add_argument("--exp", type=int, default=10)
    parser.add_argument("--pairs", type=int, default=600)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    load, hit, train = shots_of(args.exp, args.open_locked)
    load, hit = load[train == 0], hit[train == 0]
    rng = np.random.default_rng(6)
    order = np.argsort(load.sum(1) + rng.random(len(load)))
    edge = len(order) // 20                              # the emptiest and fullest 5% as well as random shots
    pool = [order[:edge], order[-edge:], order]
    a, b = (np.array([rng.choice(pool[k]) for k in rng.integers(3, size=args.pairs)]) for _ in range(2))
    keep = a != b
    a, b = a[keep], b[keep]
    with ProcessPoolExecutor(args.workers) as ex:
        d = np.array(list(ex.map(distance, [(load[i], load[j]) for i, j in zip(a, b)], chunksize=4)))
    n, share = load.sum(1), hit.sum(1) / load.sum(1)
    p = hit.sum() / load.sum()
    square = (share[a] - share[b]) ** 2
    noise = p * (1 - p) * (1 / n[a] + 1 / n[b])
    parts = np.array_split(np.argsort(d), 4)
    out = {"pairs": len(d), "D0 range": [float(d.min()), float(d.max())],
           "spearman of |difference| with D0": [float(v) for v in spearmanr(np.sqrt(square), d)],
           "spearman with difference of atom number": [float(v) for v in spearmanr(np.sqrt(square), abs(n[a] - n[b]))],
           "quarters": [{"D0": float(d[q].mean()), "rms difference": float(np.sqrt(square[q].mean())),
                         "counting noise if atoms were independent": float(np.sqrt(noise[q].mean()))} for q in parts]}
    print(json.dumps(out, indent=1))
    (DATA / f"pairs_{'locked' if args.open_locked else 'choosing'}_{args.exp}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
