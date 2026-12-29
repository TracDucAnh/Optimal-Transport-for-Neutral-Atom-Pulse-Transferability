"""What does theory expect for the neighbourhood that matters in a sweep? Exploratory; writes data/stage6/model_check.json.

The pulse of Kim et al.: Omega on in 0.3 us at -4 MHz, sweep to +2 MHz in 0.5 to 5 us, Omega off in 0.3 us; 6 um grid, half filled.
Ideal dynamics, and dynamics with independent phase noise on every atom (rate gamma, Lindblad operator sqrt(gamma) n, one random trajectory
per run). For an atom, two arrays that share only its m nearest atoms are run; the covariance of the two results over many atoms is the
variance explained by m atoms. 12 atoms are kept, so what lies beyond them is left out.
"""
import ctypes
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB, SRC = ROOT / "scripts" / "sweep.so", ROOT / "scripts" / "sweep.c"
KEEP, SIZES, RABI, C6 = 12, (2, 3, 4, 6, 9), 1.15, 1023e3        # MHz, MHz um^6
DT = 0.006                                                      # us
W = np.arange(-6, 7)
SITES = np.array([(x, y) for x in W for y in W if (x, y) != (0, 0)])
R2 = (SITES**2).sum(1)
_f = None


def excited(cells, sweep, gamma, rng, dt=DT):
    global _f
    if _f is None:
        _f = ctypes.CDLL(str(LIB)).sweep
        _f.restype, _f.argtypes = ctypes.c_double, [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5
    pos = 6.0 * np.r_[[(0, 0)], cells]
    n, total = len(pos), sweep + .6
    steps = int(np.ceil(total / dt))
    dt = total / steps
    t = (np.arange(steps) + .5) * dt
    omega = 2 * np.pi * RABI * np.interp(t, [0, .3, .3 + sweep, total], [0, 1, 1, 0])
    delta = 2 * np.pi * np.interp(t, [.3, .3 + sweep], [-4, 2])
    b = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float)
    r2 = ((pos[:, None] - pos[None]) ** 2).sum(2) + 1e9 * np.eye(n)
    e = 2 * np.pi * C6 * ((b @ r2**-3.0) * b).sum(1) / 2 * dt
    c, s = np.cos(e).astype(np.float32), -np.sin(e).astype(np.float32)
    a, f = np.ascontiguousarray(omega * dt), np.ascontiguousarray(delta * dt)
    kick = np.sqrt(gamma * dt) * rng.normal(size=(steps, n))
    return _f(n, steps, a.ctypes.data, f.ctypes.data, kick.ctypes.data, c.ctypes.data, s.ctypes.data)


def job(args):
    """Results of one atom: its array, the same array again, and arrays that share the m nearest atoms."""
    seed, sweep, gamma = args
    rng = np.random.default_rng([seed, 62])
    order = np.lexsort((rng.random(len(R2)), R2))              # by distance, ties at random
    full = rng.random(len(order)) < .5
    nearest = lambda f: SITES[order[np.flatnonzero(f)[:KEEP - 1]]]  # noqa: E731
    out = [excited(nearest(full), sweep, gamma, rng), excited(nearest(full), sweep, gamma, rng) if gamma else np.nan]
    for m in SIZES:
        last = np.flatnonzero(full)[m - 2]
        other = full.copy()
        other[last + 1:] = rng.random(len(order) - last - 1) < .5
        out.append(excited(nearest(other), sweep, gamma, rng))
    return out


def summary(x):
    if np.isnan(x[0, 1]):
        x = x.copy()
        x[:, 1] = x[:, 0]
    cov = lambda y: np.array([np.cov(y[:, 0], y[:, k])[0, 1] for k in range(1, y.shape[1])])  # noqa: E731

    def reach(y):
        c = cov(y)
        g = np.r_[0, np.maximum.accumulate(c[1:] / c[0]), 1]
        size = [1, *SIZES, KEEP]
        k = int(np.argmax(g >= .9))
        return size[k - 1] + (.9 - g[k - 1]) / (g[k] - g[k - 1]) * (size[k] - size[k - 1])
    rng = np.random.default_rng(0)
    boot = [reach(x[rng.integers(len(x), size=len(x))]) for _ in range(500)]
    c, p = cov(x), x[:, 0].mean()
    return {"excited": float(p), "explained variance / p(1-p)": float(c[0] / p / (1 - p)), "share by m": dict(zip(map(str, SIZES), (c[1:] / c[0]).round(3).tolist())),
            "reach": [reach(x), *map(float, np.percentile(boot, [2.5, 97.5]))]}


if __name__ == "__main__":
    subprocess.run(["clang", "-O3", "-ffast-math", "-march=native", "-shared", "-fPIC", "-o", str(LIB), str(SRC)], check=True)
    count, sweeps, gammas = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, (.5, 1.5, 3., 5.), (0., .3, 1.)
    rng = np.random.default_rng(1)
    cells = [SITES[np.lexsort((rng.random(len(R2)), R2 + 1e9 * (rng.random(len(R2)) < .5)))[:KEEP - 1]] for _ in range(6)]
    step = max(abs(excited(c, 1.5, 0, rng) - excited(c, 1.5, 0, rng, DT / 4)) for c in cells)
    out = {"largest change with steps four times shorter": step, "atoms": count}
    print(out, flush=True)
    raw = {}
    with Pool(6) as pool:
        for g in gammas:
            for s in sweeps:
                raw[f"{g}/{s}"] = np.array(pool.map(job, [(k, s, g) for k in range(count)], 8))
                r = summary(raw[f"{g}/{s}"])
                out[f"gamma {g} per us, sweep {s} us"] = r
                print(g, s, r, flush=True)
    LIB.unlink()
    np.savez_compressed(ROOT / "data" / "stage6" / "model_check.npz", **raw)
    (ROOT / "data" / "stage6" / "model_check.json").write_text(json.dumps(out, indent=1))
