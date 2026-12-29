"""Does the neighbourhood that matters really shrink for slow sweeps? Exploratory: made after the locked shots were opened.

  check_stage6_reach.py      about three minutes; writes data/stage6/reach_check.json. Uses the choosing part only.

A weaker signal, or fewer shots to learn from, could make the needed neighbourhood look smaller. So every experiment
learns from the same number of shots, and the fast sweeps are also run after replacing a share of their outcomes by draws from the rate of
the site, until their gain is about that of the slowest sweep. Such noise weakens the signal at every distance alike.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import grid  # noqa: E402
from scripts.run_stage6 import DATA, shots_of, summary  # noqa: E402

SHOTS = 9700


def run(job):
    exp, share, seed = job
    load, hit, train = shots_of(exp, False)
    rng = np.random.default_rng([exp, seed, 61])
    learn = np.flatnonzero(train > 0)
    learn = np.sort(rng.permutation(learn)[:SHOTS])
    use = np.r_[learn, np.flatnonzero(train == 0)]
    load, hit, train = load[use], hit[use].copy(), grid.folds(len(learn), int((train == 0).sum()))
    if share:
        rate = hit[train > 0].sum(0) / np.maximum(load[train > 0].sum(0), 1)
        swap = rng.random(hit.shape) < share
        hit = np.where(swap, (rng.random(hit.shape) < rate) & (load == 1), hit).astype(np.uint8)
    test = train == 0
    judge = lambda p: grid.shot_loss(p[test], load[test], hit[test])  # noqa: E731
    loss = {"site": judge(grid.calibrate(None, load, hit, train)), "degree": judge(grid.calibrate(grid.degree_rate(load, hit, train), load, hit, train))}
    loss["m1"], prev = loss["site"], np.full(load.shape, hit[train > 0].sum() / load[train > 0].sum(), np.float32)
    for m in grid.SIZES[1:]:
        options = []
        for kappa in grid.KAPPAS:
            rate, _ = grid.environment_rate(load, hit, train, m, kappa, prev)
            options.append((judge(grid.calibrate(rate, load, hit, train)), rate))
        loss[f"m{m}"], prev = min(options, key=lambda x: x[0].sum())
    r, _ = summary(loss, load[test].sum(1).astype(int), draws=1000)
    return {"exp": exp, "sweep (us)": grid.SWEEP[exp], "share replaced": share, "learning shots": len(learn), "excited or lost": float(hit[test].sum() / load[test].sum()),
            "gain": {k: v[0] for k, v in r["gain"].items()}, "gain m13": r["gain"]["m13"], "reach": r["reach"]}


if __name__ == "__main__":
    first = [(e, 0, 0) for e in (5, *range(10, 19))]
    with ProcessPoolExecutor(6) as pool:
        plain = list(pool.map(run, first))
        goal = plain[-1]["gain m13"][0]
        more = [(r["exp"], 1 - (goal / r["gain m13"][0]) ** .5, s) for r in plain[:3] for s in (1, 2, 3)]
        weak = list(pool.map(run, more))
    (DATA / "reach_check.json").write_text(json.dumps({"equal shots": plain, "weakened to the gain of 5 us": weak}, indent=1))
    for r in plain + weak:
        print(f"{r['sweep (us)']:.1f} us, replaced {r['share replaced']:.2f}, shots {r['learning shots']}, lost {r['excited or lost']:.3f}, gain {r['gain m13'][0]:.1f}, reach {r['reach'][0]:.2f} [{r['reach'][1]:.2f}, {r['reach'][2]:.2f}]",
              "share of gain:", {k: round(v / r["gain"]["m13"], 2) for k, v in r["gain"].items() if k in ("degree", "m2", "m3", "m4", "m6", "m9")})
