"""Exploratory, made after the test: what choosing costs, and how local the score is at each pulse duration.

  python scripts/check_locality_cost.py          # about a few minutes; writes data/stage5/locality_cost.json

locality: |F_A - mean of phi(environment)| / F_A for the best pulse of A (epsilon of Proposition 1, m = 6).
shots:    per-shot standard deviation of the score, and the shots that give a standard error of 1% of the score.
time:     one core; D0 from a new target to the 100 stored arrays of its half, and one exact score.
"""
import json
import platform
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.envdist import M, Environments, env_distance  # noqa: E402
from atomarrays.geometry import distances  # noqa: E402
from atomarrays.simulate import Simulator  # noqa: E402

DATA = ROOT / "data"


def local_score(pos, theta, T, seen):
    """Mean over atoms of the term of the centre when its environment evolves alone; ties shared."""
    r, total = distances(pos), 0.0
    for i in range(len(pos)):
        others = np.delete(np.arange(len(pos)), i)
        others = others[np.argsort(r[i, others], kind="stable")]
        d = r[i, others]
        last = d[M - 2]
        sure, tied = others[d < last - 1e-6], others[abs(d - last) <= 1e-6]
        values = [Simulator(pos[np.r_[i, sure, c].astype(int)], T, centre=0).score(theta)
                  for c in combinations(tied, M - 1 - len(sure))]
        total += np.mean(values)
    return total / len(pos)


def main():
    records = load(DATA / "arrays.jsonl")
    targets = [r for r in records if r["role"] == "target"]
    out = {"made": "after the test; exploratory"}
    for t in (1, 2, 3):
        rel, shots = [], []
        for rec in targets:
            pos = np.array(rec["positions"])
            z = np.load(DATA / "stage3" / f"{t}pi" / f"opt_{rec['id']}.npz")
            theta = z["pulse"][np.argmax(z["score"])]
            sim = Simulator(pos, t * np.pi)
            F = sim.score(theta)
            obs = sim.obs.copy()
            sim.obs = obs**2
            sd = np.sqrt(sim.score(theta) - F**2)
            shots.append((sd / (0.01 * F))**2)
            if len(pos) > M:
                rel.append(abs(F - local_score(pos, theta, t * np.pi, None)) / F)
        rel = 100 * np.array(rel)
        out[f"{t}pi"] = {"targets larger than m": len(rel), "locality error % (median, 90th percentile)": [np.median(rel), np.percentile(rel, 90)],
                         "shots for 1% standard error (median, 90th percentile)": [np.median(shots), np.percentile(shots, 90)]}
        print(t, out[f"{t}pi"], flush=True)

    # time of one choice: environments of the target, then D0 to the 100 sources (stored environments)
    ms, score_ms = [], {}
    for split in ("calibration", "test"):
        lib = [Environments(np.array(r["positions"])) for r in records if (r["split"], r["role"]) == (split, "source")]
        for rec in [r for r in targets if r["split"] == split]:
            start = time.perf_counter()
            e = Environments(np.array(rec["positions"]))
            [env_distance(a, e) for a in lib]
            ms.append(1000 * (time.perf_counter() - start))
    for n in (8, 14):
        sim = Simulator(np.array(next(r for r in targets if r["n"] == n)["positions"]), 2 * np.pi)
        theta = np.r_[np.full(4, .5), np.zeros(5)]
        start = time.perf_counter()
        for _ in range(20):
            sim.score(theta)
        score_ms[n] = 1000 * (time.perf_counter() - start) / 20
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    out["time"] = {"machine": chip or platform.processor(), "choice among 100, ms (median, max)": [np.median(ms), max(ms)],
                   "one exact score at 2pi, ms, by atoms": score_ms}
    print(out["time"])
    (DATA / "stage5" / "locality_cost.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
