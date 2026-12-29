"""Stage 6: does the environment of an atom set its response on a real machine? (Kim et al. 2024)

Each shot is a new random array under the same pulse. Shots are split 60 / 20 / 20: learn, choose, locked.
Without --open-locked, the outcomes of locked shots are erased on loading; results are for the choosing part and
the shrinkage is written to frozen6.json. With it, the frozen numbers are used on the locked part.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import grid  # noqa: E402

DATA = ROOT / "data" / "stage6"
LEARN = 11845                   # training shots, equal for the long experiments (60% of the smallest, Exp. 17)
MAIN, SHORT, LONG = 10, 5, 18   # 1.0, 0.5 and 5.0 us


def split(exp, filled):
    """Learning, choosing and locked shots. filled: loading photo, shots x sites.

    The last 5000 shots of Exp. 18 are copies of the 5000 before, and Exp. 11 ends with 310 empty ones.
    Of equal loadings only one is kept, in the first part that holds it, so no locked shot has a twin outside.
    """
    shots = len(filled)
    order = np.random.default_rng([20261228, exp]).permutation(shots)
    part = np.repeat([0, 1, 2], np.diff([0, int(0.6 * shots), int(0.8 * shots), shots]))
    _, first = np.unique(np.packbits(filled[order], axis=1), axis=0, return_index=True)      # first in this order
    first = np.sort(first)
    first = first[filled[order[first]].any(1)]
    learn, choose, locked = (order[first[part[first] == k]] for k in range(3))
    return learn[:LEARN], choose, locked


def shots_of(exp, open_locked):
    """Filled sites, lost atoms, and training flag. Only the judged part follows the training part."""
    raw = loadmat(DATA / "raw" / f"Exp{exp}.mat", variable_names=["fluodigreshape"])["fluodigreshape"]
    learn, choose, locked = split(exp, raw[:, 0].T)
    judged = locked if open_locked else choose
    use = np.r_[learn, judged]
    load = raw[:, 0, use].T.astype(np.uint8)
    hit = (load == 1) & (raw[:, 1, use].T == 0)
    return load, hit.astype(np.uint8), grid.folds(len(learn), len(judged))


def work(job):
    exp, open_locked, kappas = job
    t0 = time.time()
    load, hit, train = shots_of(exp, open_locked)
    test = train == 0
    judge = lambda p: grid.shot_loss(p[test], load[test], hit[test])  # noqa: E731
    atoms = load[test].sum(1).astype(int)
    learned = load[train > 0].astype(bool)
    by_row = np.array([hit[train > 0][:, grid.ROW == r].sum() / learned[:, grid.ROW == r].sum() for r in range(grid.ROWS)])
    loss = {"row": judge(np.broadcast_to(by_row[grid.ROW], load.shape)),
            "site": judge(grid.calibrate(None, load, hit, train)),
            "degree": judge(grid.calibrate(grid.degree_rate(load, hit, train), load, hit, train))}
    prev = np.full(load.shape, hit[train > 0].sum() / learned.sum(), np.float32)
    chosen, kinds = {}, {}
    loss["m1"] = loss["site"]
    for m in grid.SIZES[1:]:
        best = None
        for kappa in ([kappas[str(m)]] if kappas else grid.KAPPAS):
            rate, count = grid.environment_rate(load, hit, train, m, kappa, prev)
            value = judge(grid.calibrate(rate, load, hit, train))
            if best is None or value.sum() < best[0].sum():
                best = value, rate, kappa
        loss[f"m{m}"], prev, chosen[m] = best
        kinds[m] = count
    return exp, loss, atoms, chosen, kinds, float(hit[train > 0].sum() / learned.sum()), time.time() - t0


def summary(loss, atoms, draws=4000, seed=0):
    """Gains over the site alone, in millibits per atom, with intervals that resample shots."""
    names = list(loss)
    L = np.array([loss[n] for n in names])
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(atoms), np.full(len(atoms), 1 / len(atoms)), draws)
    boot = 1000 * (W @ L.T) / (W @ atoms)[:, None]                       # draws x predictors
    mean = 1000 * L.sum(1) / atoms.sum()
    at = names.index
    ci = lambda x: [float(v) for v in np.quantile(x, (0.025, 0.975))]  # noqa: E731
    out = {"loss of the site alone (mbit)": mean[at("site")],
           "gain": {n: [mean[at("site")] - mean[at(n)], *ci(boot[:, at("site")] - boot[:, at(n)])] for n in names},
           "m6 over degree": [mean[at("degree")] - mean[at("m6")], *ci(boot[:, at("degree")] - boot[:, at("m6")])]}
    cols = [at(f"m{m}") for m in grid.SIZES]
    reaches = np.array([grid.reach(b[cols[0]] - b[cols]) for b in boot])
    out["reach"] = [grid.reach(mean[cols[0]] - mean[cols]), *ci(reaches)]
    return out, reaches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-locked", action="store_true")
    parser.add_argument("--exps", type=int, nargs="*", default=list(grid.SWEEP))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    name, frozen = "locked" if args.open_locked else "choosing", {}
    if args.open_locked:
        frozen = json.loads((DATA / "frozen6.json").read_text())
        log = DATA / "locked_opened.json"
        seen = json.loads(log.read_text()) if log.exists() else []
        if seen:
            print("WARNING: the locked shots have been opened before:", seen)
        log.write_text(json.dumps(seen + [time.strftime("%Y-%m-%d %H:%M:%S")]))
    results, reaches, kappas = {}, {}, {}
    jobs = [(e, args.open_locked, frozen.get(str(e))) for e in args.exps]
    with ProcessPoolExecutor(args.workers) as pool:
        for exp, loss, atoms, chosen, kinds, lost, seconds in pool.map(work, jobs):
            r, reaches[exp] = summary(loss, atoms)
            results[exp] = {"sweep (us)": grid.SWEEP[exp], "judged shots": len(atoms), "atoms": int(atoms.sum()),
                            "lost": lost, "environments": kinds, **r}
            kappas[exp] = chosen
            print(f"Exp {exp:2d} {grid.SWEEP[exp]:.1f} us, {seconds:.0f} s, lost {lost:.2f} | gain over site (mbit): degree "
                  f"{r['gain']['degree'][0]:.1f}; " + ", ".join(f"m{m} {r['gain'][f'm{m}'][0]:.1f}" for m in grid.SIZES[1:])
                  + f" | m6 - degree {r['m6 over degree'][0]:.2f} [{r['m6 over degree'][1]:.2f}, {r['m6 over degree'][2]:.2f}]"
                  f" | reach {r['reach'][0]:.1f} [{r['reach'][1]:.1f}, {r['reach'][2]:.1f}]", flush=True)
    if {MAIN, SHORT, LONG} <= set(results):
        d = reaches[LONG] - reaches[SHORT]
        lo, hi = np.quantile(d, (0.025, 0.975))
        planned = {"m6 over degree at 1.0 us (mbit per atom)": results[MAIN]["m6 over degree"],
                   "reach at 5 us minus reach at 0.5 us (atoms)": [
                       results[LONG]["reach"][0] - results[SHORT]["reach"][0], float(lo), float(hi)]}
        results["planned comparisons"] = planned
        print(json.dumps(planned, indent=1))
        (DATA / f"results_{name}.json").write_text(json.dumps(results, indent=1))
        if not args.open_locked:
            (DATA / "frozen6.json").write_text(json.dumps(kappas, indent=1))


if __name__ == "__main__":
    main()
